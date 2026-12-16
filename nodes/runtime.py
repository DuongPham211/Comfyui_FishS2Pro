"""S2 Pro inference runtime.

This is a trimmed, ComfyUI-friendly adaptation of the Fish Speech inference
path (https://github.com/fishaudio/fish-speech, Fish Audio Community License).
It loads the S2 Pro dual-AR transformer plus the DAC codec and exposes plain
functions: encode a reference clip, generate VQ codes, decode them to audio.
"""

from __future__ import annotations

import logging
import re
import sys
from copy import deepcopy
from pathlib import Path
from typing import Callable, Sequence

_VENDOR = Path(__file__).resolve().parent.parent / "_vendor"
if str(_VENDOR) not in sys.path:
    sys.path.insert(0, str(_VENDOR))

import torch
from torch import Tensor
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.utils.parametrize import is_parametrized, remove_parametrizations

from fish_speech.content_sequence import TextPart, VQPart
from fish_speech.conversation import Conversation, Message
from fish_speech.models.dac.modded_dac import (
    DAC,
    ModelArgs as CodecModelArgs,
    WindowLimitedTransformer,
)
from fish_speech.models.dac.rvq import DownsampleResidualVectorQuantize
from fish_speech.models.text2semantic.llama import DualARTransformer
from fish_speech.models.text2semantic.sampling import (
    DEFAULT_CHUNK_LENGTH,
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_K,
    DEFAULT_TOP_P,
)
from fish_speech.tokenizer import IM_END_TOKEN

logger = logging.getLogger("FishS2Pro")

SAMPLE_RATE = 44100
CODEC_SAMPLE_RATE = 44100
# Repetition Aware Sampling window used by the S2 sampler.
RAS_WIN_SIZE = 10
RAS_HIGH_TEMP = 1.0
RAS_HIGH_TOP_P = 0.9

_SPEAKER_TAG = re.compile(r"<\|speaker:(\d+)\|>")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?…。？！])\s*|\n+")


# ---------------------------------------------------------------------------
# Codec
# ---------------------------------------------------------------------------

def _transformer_module() -> WindowLimitedTransformer:
    return WindowLimitedTransformer(
        causal=True,
        window_size=128,
        input_dim=1024,
        config=CodecModelArgs(
            block_size=2048,
            n_layer=8,
            n_head=16,
            dim=1024,
            intermediate_size=3072,
            n_local_heads=-1,
            head_dim=64,
            rope_base=10000,
            norm_eps=1e-5,
            dropout_rate=0.1,
            attn_dropout_rate=0.1,
            channels_first=True,
        ),
    )


def build_codec() -> DAC:
    """Construct the S2 Pro DAC codec (architecture only, no weights)."""
    return DAC(
        sample_rate=CODEC_SAMPLE_RATE,
        encoder_dim=64,
        encoder_rates=[2, 4, 8, 8],
        decoder_dim=1536,
        decoder_rates=[8, 8, 4, 2],
        encoder_transformer_layers=[0, 0, 0, 4],
        decoder_transformer_layers=[4, 0, 0, 0],
        quantizer=DownsampleResidualVectorQuantize(
            input_dim=1024,
            n_codebooks=9,
            codebook_size=1024,
            codebook_dim=8,
            quantizer_dropout=0.5,
            downsample_factor=[2, 2],
            post_module=_transformer_module(),
            pre_module=_transformer_module(),
            semantic_codebook_size=4096,
        ),
        transformer_general_config=CodecModelArgs,
    )


@torch.no_grad()
def load_codec(
    checkpoint_path: str | Path,
    device: torch.device | str,
    dtype: torch.dtype,
) -> DAC:
    """Load ``codec.pth`` into the S2 Pro DAC codec."""
    codec = build_codec()
    state_dict = torch.load(
        str(checkpoint_path), map_location="cpu", mmap=True, weights_only=True
    )
    if "state_dict" in state_dict:
        state_dict = state_dict["state_dict"]
    if any("generator" in key for key in state_dict):
        state_dict = {
            key.replace("generator.", ""): value
            for key, value in state_dict.items()
            if "generator." in key
        }
    # Non-persistent buffers are recomputed by the module, not stored.
    rebuilt_buffers = {
        f"{name}.{buffer}" if name else buffer
        for name, module in codec.named_modules()
        for buffer in module._non_persistent_buffers_set
    }
    state_dict = {
        key: value for key, value in state_dict.items() if key not in rebuilt_buffers
    }
    codec.load_state_dict(state_dict, strict=True)
    codec.eval()
    for module in list(codec.modules()):
        if is_parametrized(module, "weight"):
            remove_parametrizations(module, "weight", leave_parametrized=True)
        elif hasattr(module, "weight_g"):
            torch.nn.utils.remove_weight_norm(module)
    codec.to(device=device, dtype=dtype)
    codec.eval()
    return codec


# ---------------------------------------------------------------------------
# Transformer
# ---------------------------------------------------------------------------

@torch.no_grad()
def load_transformer(
    model_dir: str | Path,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
    max_seq_len: int = 0,
    kv_cache_dtype: torch.dtype | None = None,
) -> DualARTransformer:
    """Load the S2 Pro dual-AR transformer from a HuggingFace-style folder.

    ``device`` may be None to keep the weights on CPU, which lets the caller
    quantize layer by layer before moving the smaller model to the GPU.
    ``max_seq_len`` caps the context before the model is built, which also caps
    the (max_seq_len x max_seq_len) causal mask and the KV cache.
    ``kv_cache_dtype`` of ``torch.int8`` stores the slow-stack KV cache as INT8.
    """
    model = DualARTransformer.from_pretrained(
        str(model_dir),
        load_weights=True,
        max_length=max_seq_len if max_seq_len > 0 else None,
    )
    model.kv_cache_dtype = kv_cache_dtype
    if device is not None:
        model = model.to(device=device, dtype=dtype)
    model.eval()
    model._cache_setup_done = False
    return model


# ---------------------------------------------------------------------------
# Sampling and generation (adapted from fish_speech.models.text2semantic)
# ---------------------------------------------------------------------------

def kv_bytes_per_token(config, dtype: torch.dtype) -> int:
    """Bytes of KV cache the slow AR stack needs for one more token."""
    if dtype == torch.int8:
        cached = 2 * config.n_layer * config.n_local_heads * config.head_dim
        groups = max(1, config.head_dim // 64)
        scales = 2 * config.n_layer * config.n_local_heads * groups * 2  # fp16
        return cached + scales
    element = max(1, torch.finfo(dtype).bits // 8)
    slow = 2 * config.n_layer * config.n_local_heads * config.head_dim * element
    # The fast stack only caches ``num_codebooks`` positions, so it is a fixed
    # cost rather than a per-token one and is left out of this estimate.
    return slow


def vram_limited_length(
    device: torch.device,
    config,
    dtype: torch.dtype,
    needed: int,
    reserve_mb: int = 256,
) -> int:
    """Cap a KV length to what the currently free VRAM can hold.

    Returns ``needed`` unchanged on CPU/MPS or when ComfyUI's memory manager is
    unavailable, so callers keep working outside a ComfyUI process.
    """
    if device.type not in ("cuda", "xpu"):
        return needed
    try:
        import comfy.model_management as mm
    except ImportError:
        return needed
    per_token = kv_bytes_per_token(config, dtype)
    if per_token <= 0:
        return needed
    reserve = int(mm.extra_reserved_memory()) + reserve_mb * 1024 ** 2
    budget = max(0, int(mm.get_free_memory(device)) - reserve)
    return min(needed, budget // per_token)


def _multinomial_sample_one_no_sync(probs_sort: Tensor) -> Tensor:
    q = torch.rand_like(probs_sort)
    q = -torch.log(q)
    return torch.argmax(probs_sort / q, dim=-1, keepdim=True).to(dtype=torch.int)


def _logits_to_probs(
    logits: Tensor,
    temperature: Tensor,
    top_p: Tensor,
    top_k: int,
) -> Tensor:
    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
    cum_probs = torch.cumsum(torch.nn.functional.softmax(sorted_logits, dim=-1), dim=-1)

    indices = torch.arange(sorted_logits.shape[-1], device=sorted_logits.device)
    top_k_mask = indices >= top_k
    sorted_indices_to_remove = (cum_probs > top_p) | top_k_mask
    sorted_indices_to_remove[..., 0] = False

    indices_to_remove = sorted_indices_to_remove.scatter(
        dim=-1, index=sorted_indices, src=sorted_indices_to_remove
    )
    logits = torch.where(indices_to_remove, float("-Inf"), logits)
    logits = logits / torch.clip(temperature, min=1e-5)
    return torch.nn.functional.softmax(logits, dim=-1)


def _sample(
    logits: Tensor,
    temperature: Tensor,
    top_p: Tensor,
    top_k: int,
) -> tuple[Tensor, Tensor]:
    probs = _logits_to_probs(
        logits=logits[0, -1],
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
    )
    return _multinomial_sample_one_no_sync(probs), probs


def _decode_one_token_ar(
    model: DualARTransformer,
    x: Tensor,
    input_pos: Tensor,
    temperature: Tensor,
    top_p: Tensor,
    top_k: int,
    semantic_logit_bias: Tensor,
    previous_tokens: Tensor | None = None,
    kv_len: int | None = None,
) -> Tensor:
    forward_result = model.forward_generate(x, input_pos, kv_len=kv_len)
    logits = forward_result.logits
    hidden_states = forward_result.hidden_states

    biased_logits = logits + semantic_logit_bias
    main_token_normal = _sample(
        biased_logits, temperature=temperature, top_p=top_p, top_k=top_k
    )[0]

    high_temp = torch.tensor(
        RAS_HIGH_TEMP, device=temperature.device, dtype=temperature.dtype
    )
    high_top_p = torch.tensor(
        RAS_HIGH_TOP_P, device=top_p.device, dtype=top_p.dtype
    )
    main_token_high = _sample(
        biased_logits, temperature=high_temp, top_p=high_top_p, top_k=top_k
    )[0]

    if previous_tokens is not None:
        in_window = (previous_tokens[0] == main_token_normal).any()
        is_semantic = (main_token_normal >= model.config.semantic_begin_id) & (
            main_token_normal <= model.config.semantic_end_id
        )
        should_use_high = in_window & is_semantic
        main_token_normal = torch.where(
            should_use_high, main_token_high, main_token_normal
        )

    codebooks = [main_token_normal]

    input_pos = torch.tensor([0], device=hidden_states.device, dtype=torch.long)
    model.forward_generate_fast(hidden_states, input_pos)

    a = codebooks[0] - model.config.semantic_begin_id
    a = torch.clamp(a, min=0, max=model.config.codebook_size - 1)
    hidden_states = model.fast_embeddings(a)
    codebooks.append(a)

    for codebook_idx in range(1, model.config.num_codebooks):
        input_pos = torch.tensor(
            [codebook_idx], device=hidden_states.device, dtype=torch.long
        )
        logits = model.forward_generate_fast(hidden_states, input_pos)
        a = _sample(logits, temperature=temperature, top_p=top_p, top_k=top_k)[0]
        hidden_states = model.fast_embeddings(a)
        codebooks.append(a)

    return torch.stack(codebooks, dim=1).T


def _decode_n_tokens(
    model: DualARTransformer,
    cur_token: Tensor,
    input_pos: Tensor,
    num_new_tokens: int,
    temperature: Tensor,
    top_p: Tensor,
    top_k: int,
    semantic_logit_bias: Tensor,
    kv_start_pos: int,
    progress: Callable[[int, int], None] | None = None,
) -> Tensor:
    previous_tokens = torch.zeros(
        (model.config.num_codebooks + 1, RAS_WIN_SIZE),
        dtype=torch.int,
        device=cur_token.device,
    )
    new_tokens = []
    im_end_id = model.tokenizer.get_token_id(IM_END_TOKEN)

    for i in range(num_new_tokens):
        _check_interrupt()
        with sdpa_kernel(SDPBackend.MATH):
            next_token = _decode_one_token_ar(
                model=model,
                x=cur_token,
                input_pos=input_pos,
                previous_tokens=previous_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                semantic_logit_bias=semantic_logit_bias,
                kv_len=kv_start_pos + i + 1,
            ).clone()

        input_pos += 1
        cur_token = next_token.view(1, model.config.num_codebooks + 1, -1)
        previous_tokens = previous_tokens.roll(-1, dims=1)
        previous_tokens[:, -1] = next_token.view(
            model.config.num_codebooks + 1, -1
        )[:, 0]
        new_tokens.append(next_token)
        if progress is not None:
            progress(i + 1, num_new_tokens)

        if cur_token[0, 0, -1] == im_end_id:
            break

    if not new_tokens:
        return cur_token.new_empty((model.config.num_codebooks + 1, 0))
    return torch.cat(new_tokens, dim=1)


def _generated_codes(
    y: Tensor, prompt_length: int, im_end_id: int
) -> Tensor:
    end = y.size(1) - int(y[0, -1].item() == im_end_id)
    return y[1:, prompt_length:end].clone()


@torch.inference_mode()
def _generate(
    model: DualARTransformer,
    prompt: Tensor,
    max_new_tokens: int,
    progress: Callable[[int, int], None] | None = None,
    temperature: float = DEFAULT_TEMPERATURE,
    top_p: float = DEFAULT_TOP_P,
    top_k: int = DEFAULT_TOP_K,
) -> Tensor:
    T = prompt.size(1)
    prompt = prompt[None]
    device = prompt.device
    dtype = next(model.parameters()).dtype

    if T >= model.config.max_seq_len:
        raise ValueError(
            f"Input sequence length {T} exceeds max_seq_len {model.config.max_seq_len}"
        )

    if max_new_tokens > 0:
        max_new_tokens = min(max_new_tokens, model.config.max_seq_len - T)
    else:
        max_new_tokens = model.config.max_seq_len - T
    if max_new_tokens < 1:
        raise ValueError(
            f"Input sequence length {T} leaves no room in max_seq_len "
            f"{model.config.max_seq_len}"
        )

    # Size the KV cache to the tokens this run can actually produce and to the
    # VRAM that is free right now instead of always reserving max_seq_len.
    kv_dtype = getattr(model, "kv_cache_dtype", None) or dtype
    capacity = vram_limited_length(device, model.config, kv_dtype, T + max_new_tokens)
    if capacity <= T:
        raise ValueError(
            f"Not enough free VRAM for the prompt: the KV cache needs room for "
            f"{T + 1} tokens but only {capacity} fit. Lower max_seq_len, use a "
            "smaller quantization, or free VRAM."
        )
    if capacity < T + max_new_tokens:
        logger.warning(
            "Capping generation to %d tokens to fit the KV cache in free VRAM",
            capacity - T,
        )
        max_new_tokens = capacity - T
    T_new = T + max_new_tokens

    with torch.device(device):
        model.setup_caches(
            max_batch_size=1,
            max_seq_len=capacity,
            dtype=dtype,
        )
    model._cache_setup_done = True

    codebook_dim = 1 + model.config.num_codebooks
    input_pos = torch.arange(0, T, device=device, dtype=torch.long)
    empty = torch.empty(
        (codebook_dim, T_new), dtype=prompt.dtype, device=device
    )
    empty[:, :T] = prompt
    seq = empty

    temperature_t = torch.tensor(temperature, device=device, dtype=dtype)
    top_p_t = torch.tensor(top_p, device=device, dtype=dtype)

    vocab_size = model.config.vocab_size
    semantic_logit_bias = torch.full(
        (1, 1, vocab_size), float("-inf"), device=device, dtype=dtype
    )
    semantic_logit_bias[
        0, 0, model.config.semantic_begin_id : model.config.semantic_end_id + 1
    ] = 0.0
    semantic_logit_bias[0, 0, model.tokenizer.get_token_id(IM_END_TOKEN)] = 0.0

    first_token = _decode_one_token_ar(
        model,
        prompt.view(1, codebook_dim, -1),
        input_pos,
        temperature_t,
        top_p_t,
        top_k,
        semantic_logit_bias,
        kv_len=T,
    ).clone()
    seq[:, T : T + 1] = first_token

    input_pos = torch.tensor([T], device=device, dtype=torch.int)
    x = _decode_n_tokens(
        model,
        first_token.view(1, codebook_dim, -1),
        input_pos,
        max_new_tokens - 1,
        temperature=temperature_t,
        top_p=top_p_t,
        top_k=top_k,
        semantic_logit_bias=semantic_logit_bias,
        kv_start_pos=T,
        progress=progress,
    )
    seq = seq[:, : T + 1 + x.size(1)]
    seq[:, T + 1 :] = x
    return seq


# ---------------------------------------------------------------------------
# Prompt building and long-form generation
# ---------------------------------------------------------------------------

def _split_text_by_speaker(text: str) -> list[str]:
    pattern = r"(<\|speaker:\d+\|>)"
    parts = re.split(pattern, text)
    turns = []
    i = 0
    while i < len(parts):
        part = parts[i].strip()
        if re.match(pattern, part):
            if i + 1 < len(parts):
                turns.append((part + parts[i + 1]).strip())
                i += 2
            else:
                turns.append(part)
                i += 1
        else:
            i += 1
    return turns


def _group_turns_into_batches(
    turns: list[str], max_speakers: int = 5, max_bytes: int = 300
) -> list[str]:
    batches: list[str] = []
    current: list[str] = []
    current_bytes = 0
    for turn in turns:
        turn_bytes = len(turn.encode("utf-8"))
        if (len(current) >= max_speakers) or (
            current_bytes + turn_bytes > max_bytes and current
        ):
            batches.append("\n".join(current))
            current = [turn]
            current_bytes = turn_bytes
        else:
            current.append(turn)
            current_bytes += turn_bytes
    if current:
        batches.append("\n".join(current))
    return batches


def _split_by_bytes(text: str, max_bytes: int) -> list[str]:
    """Split plain text at sentence boundaries into chunks under max_bytes."""
    if max_bytes <= 0 or len(text.encode("utf-8")) <= max_bytes:
        return [text]
    sentences = [part for part in _SENTENCE_SPLIT.split(text) if part]
    if not sentences:
        return [text]
    chunks: list[str] = []
    current = ""
    for sentence in sentences:
        if current:
            separator = "" if current[-1] in "。？！…" else " "
            candidate = f"{current}{separator}{sentence}"
        else:
            candidate = sentence
        if current and len(candidate.encode("utf-8")) > max_bytes:
            chunks.append(current)
            current = sentence
        else:
            current = candidate
    if current:
        chunks.append(current)
    return chunks


def split_text_batches(text: str, chunk_length: int) -> list[str]:
    turns = _split_text_by_speaker(text)
    if turns:
        return _group_turns_into_batches(turns, max_speakers=5, max_bytes=chunk_length)
    return _split_by_bytes(text, chunk_length)


def _tag_prompt_text(text: str, speaker: int) -> str:
    if _SPEAKER_TAG.search(text):
        return text
    return f"<|speaker:{speaker}|>{text}"


def generate_codes(
    model: DualARTransformer,
    text: str,
    prompt_texts: Sequence[str] | None = None,
    prompt_tokens: Sequence[Tensor] | None = None,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    top_p: float = DEFAULT_TOP_P,
    top_k: int = DEFAULT_TOP_K,
    temperature: float = DEFAULT_TEMPERATURE,
    chunk_length: int = DEFAULT_CHUNK_LENGTH,
    progress: Callable[[int, int], None] | None = None,
) -> Tensor:
    """Generate VQ codes for ``text``, returning ``[num_codebooks, frames]``."""
    prompt_texts = list(prompt_texts or [])
    prompt_tokens = [codes.cpu() for codes in (prompt_tokens or [])]
    use_prompt = bool(prompt_texts) and bool(prompt_tokens)
    if use_prompt and len(prompt_texts) != len(prompt_tokens):
        raise ValueError("Every reference needs both a transcript and audio codes")

    tokenizer = model.tokenizer
    conversation = Conversation()
    if use_prompt:
        tagged = [
            _tag_prompt_text(text, index)
            for index, text in enumerate(prompt_texts)
        ]
        all_codes = torch.cat(prompt_tokens, dim=1)
        system_parts = [
            TextPart(
                text="convert the provided text to speech reference to the following:\n\nText:\n",
                cal_loss=False,
            ),
            TextPart(text="\n".join(tagged), cal_loss=False),
            TextPart(text="\n\nSpeech:\n", cal_loss=False),
            VQPart(codes=all_codes, cal_loss=False),
        ]
    else:
        system_parts = [
            TextPart(text="convert the provided text to speech", cal_loss=False)
        ]

    conversation.append(
        Message(
            role="system",
            parts=system_parts,
            cal_loss=False,
            add_im_start=True,
            add_im_end=True,
        )
    )

    batches = split_text_batches(text, chunk_length)
    im_end_id = tokenizer.get_token_id(IM_END_TOKEN)
    all_generated: list[Tensor] = []

    for batch_index, batch_text in enumerate(batches):
        conversation.append(
            Message(
                role="user",
                parts=[TextPart(text=batch_text, cal_loss=False)],
                cal_loss=False,
                add_im_start=True,
                add_im_end=True,
            )
        )
        conversation_gen = deepcopy(conversation)
        conversation_gen.append(
            Message(
                role="assistant",
                parts=[],
                cal_loss=False,
                modality="voice",
                add_im_start=True,
                add_im_end=False,
            )
        )

        encoded, _, _ = conversation_gen.encode_for_inference(
            tokenizer, num_codebooks=model.config.num_codebooks
        )
        max_length = model.config.max_seq_len
        if encoded.size(1) > max_length - 2048:
            raise ValueError(
                f"Prompt is too long: {encoded.size(1)} > {max_length - 2048}"
            )
        encoded = encoded.to(device=next(model.parameters()).device)
        prompt_length = encoded.size(1)

        y = _generate(
            model=model,
            prompt=encoded,
            max_new_tokens=max_new_tokens,
            progress=progress,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
        )
        codes = _generated_codes(y, prompt_length, im_end_id)
        if codes.size(1) == 0:
            logger.warning(
                "Fish S2 Pro emitted EOS before any audio frame for batch %d",
                batch_index,
            )
            conversation.messages.pop()
        else:
            conversation.append(
                Message(
                    role="assistant",
                    parts=[VQPart(codes=codes.cpu(), cal_loss=False)],
                    cal_loss=False,
                    modality="voice",
                    add_im_start=True,
                    add_im_end=True,
                )
            )
            all_generated.append(codes)
        del y, encoded

    if not all_generated:
        raise RuntimeError("No audio was generated; check the input text.")
    return torch.cat(all_generated, dim=1)


# ---------------------------------------------------------------------------
# Reference audio and decoding
# ---------------------------------------------------------------------------

def _resample(wav: Tensor, source_sr: int, target_sr: int) -> Tensor:
    if source_sr == target_sr:
        return wav
    try:
        import torchaudio
        return torchaudio.functional.resample(wav, source_sr, target_sr)
    except (ImportError, RuntimeError):
        import soxr
        mono = (wav.mean(dim=0) if wav.dim() > 1 else wav).cpu().numpy()
        return torch.from_numpy(
            soxr.resample(mono, source_sr, target_sr)
        ).to(wav.dtype)


@torch.inference_mode()
def encode_reference(codec: DAC, waveform: Tensor, sample_rate: int) -> Tensor:
    """Encode a ComfyUI waveform ``[B, C, T]`` into ``[codebooks, frames]`` codes."""
    wav = waveform[0].float()
    if wav.dim() > 1:
        wav = wav.mean(dim=0)
    wav = _resample(wav, sample_rate, codec.sample_rate)
    dtype = next(codec.parameters()).dtype
    codec_device = next(codec.parameters()).device
    wav = wav.to(device=codec_device, dtype=dtype)
    audios = wav[None, None]
    lengths = torch.tensor(
        [audios.shape[2]], device=codec_device, dtype=torch.long
    )
    indices, feature_lengths = codec.encode(audios, lengths)
    return indices[0, :, : feature_lengths[0]].cpu()


@torch.inference_mode()
def decode_codes(codec: DAC, codes: Tensor) -> Tensor:
    """Decode ``[codebooks, frames]`` VQ codes into a mono waveform."""
    codes = codes.to(device=next(codec.parameters()).device, dtype=torch.long)
    audio = codec.from_indices(codes[None])
    return audio[0, 0].float().cpu()


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _check_interrupt() -> None:
    try:
        import comfy.model_management as mm
        mm.throw_exception_if_processing_interrupted()
    except ImportError:
        pass


def normalize_speaker_tags(text: str) -> str:
    """Turn ``[Speaker_1]:`` style tags into ``<|speaker:0|>``."""
    def replace(match: re.Match) -> str:
        return f"<|speaker:{max(0, int(match.group(1)) - 1)}|>"

    text = re.sub(r"\[speaker_(\d+)\]:\s*", replace, text, flags=re.IGNORECASE)
    return text
