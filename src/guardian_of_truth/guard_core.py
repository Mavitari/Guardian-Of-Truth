from __future__ import annotations

import json
import pickle
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

PROBE_LAYERS = [11, 15, 19]
PROBE_VEC_LAYERS = [11]


def compute_residual_dynamics(
    hidden_dict: dict,
    probe_layers: list,
    answer_start: int,
    seq_len: int,
) -> np.ndarray:
    feats = []
    prev_hs = None
    for idx in probe_layers:
        hs = hidden_dict[f"layer_{idx}"][0][answer_start:seq_len].float()
        n = hs.shape[0]

        if prev_hs is not None and n > 0:
            delta = hs - prev_hs
            delta_norm = delta.norm(dim=-1)

            feats.append(delta_norm.mean().item())
            feats.append(delta_norm.std().item() if n > 1 else 0.0)

            cos = F.cosine_similarity(prev_hs, hs, dim=-1)
            feats.append(cos.mean().item())
            feats.append(cos.min().item())

            prev_norm = prev_hs.norm(dim=-1)
            cur_norm = hs.norm(dim=-1)
            rel_change = (cur_norm - prev_norm) / (prev_norm + 1e-10)
            feats.append(rel_change.mean().item())

        prev_hs = hs

    first_hs = hidden_dict[f"layer_{probe_layers[0]}"][0][answer_start:seq_len].float()
    last_hs = hidden_dict[f"layer_{probe_layers[-1]}"][0][answer_start:seq_len].float()
    if first_hs.shape[0] > 0:
        global_cos = F.cosine_similarity(first_hs, last_hs, dim=-1)
        feats.append(global_cos.mean().item())
        feats.append(global_cos.std().item() if first_hs.shape[0] > 1 else 0.0)

        total_delta_norm = (last_hs - first_hs).norm(dim=-1)
        feats.append(total_delta_norm.mean().item())
    else:
        feats.extend([1.0, 0.0, 0.0])

    return np.array(feats, dtype=np.float32)


def get_residual_dynamics_names(probe_layers: list) -> list[str]:
    names = []
    for i in range(1, len(probe_layers)):
        la, lb = probe_layers[i - 1], probe_layers[i]
        names += [
            f"rdyn_L{la}_L{lb}_delta_norm_mean",
            f"rdyn_L{la}_L{lb}_delta_norm_std",
            f"rdyn_L{la}_L{lb}_cos_mean",
            f"rdyn_L{la}_L{lb}_cos_min",
            f"rdyn_L{la}_L{lb}_rel_change_mean",
        ]
    la, lb = probe_layers[0], probe_layers[-1]
    names += [
        f"rdyn_L{la}_L{lb}_global_cos_mean",
        f"rdyn_L{la}_L{lb}_global_cos_std",
        f"rdyn_L{la}_L{lb}_total_delta_norm",
    ]
    return names


def compute_logit_lens_kl(
    model,
    hidden_dict: dict,
    logits: torch.Tensor,
    probe_layers: list,
    answer_start: int,
    seq_len: int,
) -> np.ndarray:
    n_answer = seq_len - answer_start
    if n_answer == 0:
        return np.zeros(len(probe_layers) * 3, dtype=np.float32)

    final_logits = logits[0, answer_start - 1 : seq_len - 1, :].float()
    final_p = torch.softmax(final_logits, dim=-1)
    final_log_p = torch.log_softmax(final_logits, dim=-1)

    feats = []
    for idx in probe_layers:
        hs = hidden_dict[f"layer_{idx}"][0]
        ans_hs = hs[answer_start - 1 : seq_len - 1].unsqueeze(0)
        with torch.no_grad():
            ll = model.lm_head(model.model.norm(ans_hs)).float()
        layer_log_p = torch.log_softmax(ll[0], dim=-1)
        layer_p = torch.softmax(ll[0], dim=-1)

        kl = (final_p * (final_log_p - layer_log_p)).sum(dim=-1)

        feats.append(kl.mean().item())
        feats.append(kl.max().item())
        feats.append(kl.std().item() if n_answer > 1 else 0.0)

    return np.array(feats, dtype=np.float32)


def get_logit_lens_kl_names(probe_layers: list) -> list[str]:
    names = []
    for li in probe_layers:
        names += [
            f"llkl_L{li}_mean",
            f"llkl_L{li}_max",
            f"llkl_L{li}_std",
        ]
    return names


def compute_probe_delta(
    hidden_dict: dict,
    answer_start: int,
    seq_len: int,
    layer_a: int = 11,
    layer_b: int = 19,
) -> np.ndarray:
    hs_a = hidden_dict[f"layer_{layer_a}"][0].float()
    hs_b = hidden_dict[f"layer_{layer_b}"][0].float()

    ans_a = hs_a[answer_start:seq_len]
    ans_b = hs_b[answer_start:seq_len]

    if ans_a.shape[0] == 0:
        d = hs_a.shape[-1]
        return np.zeros(d * 3, dtype=np.float32)

    delta = ans_b - ans_a

    vec = torch.cat(
        [
            delta.mean(dim=0),
            delta[-1],
            (hs_b[answer_start - 1] - hs_a[answer_start - 1]),
        ],
        dim=-1,
    ).cpu().numpy()

    return vec.astype(np.float32)


class FeatureAccumulator:
    def __init__(
        self,
        model: nn.Module,
        probe_layers: list[int] | None = None,
        *,
        use_cross_layer: bool = True,
        use_residual_dynamics: bool = True,
        use_logit_lens_kl: bool = True,
        use_probe_delta: bool = True,
    ):
        self.model = model
        self.probe_layers = probe_layers or list(PROBE_LAYERS)
        self.use_cross_layer = use_cross_layer
        self.use_residual_dynamics = use_residual_dynamics
        self.use_logit_lens_kl = use_logit_lens_kl
        self.use_probe_delta = use_probe_delta
        self._hooks: list = []
        self._hidden: dict[str, torch.Tensor] = {}
        self.answer_start = 0
        self.seq_len = 0

    def attach(self) -> None:
        self._hidden.clear()
        for idx in self.probe_layers:
            name = f"layer_{idx}"

            def _make(n):
                def _fn(_, __, out):
                    h = out[0] if isinstance(out, tuple) else out
                    self._hidden[n] = h.detach()

                return _fn

            self._hooks.append(
                self.model.model.layers[idx].register_forward_hook(_make(name))
            )

    def detach(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    def __enter__(self):
        self.attach()
        return self

    def __exit__(self, *_):
        self.detach()

    def compute_features(
        self,
        logits: torch.Tensor,
        input_ids: torch.Tensor,
        answer_start: int,
    ) -> dict:
        seq_len = input_ids.shape[1]
        n_answer = seq_len - answer_start

        answer_logits = logits[0, answer_start - 1 : seq_len - 1, :].float()
        answer_ids = input_ids[0, answer_start:seq_len]
        log_probs = torch.log_softmax(answer_logits, dim=-1)
        token_lp = log_probs.gather(1, answer_ids.unsqueeze(1)).squeeze(-1)

        probs = torch.softmax(answer_logits, dim=-1)
        entropy = -(probs * torch.log(probs + 1e-10)).sum(dim=-1)
        top5 = probs.topk(min(5, probs.shape[-1]), dim=-1).values.sum(dim=-1)

        k = min(50, answer_logits.shape[-1])
        topk_logits = answer_logits.topk(k, dim=-1).values
        topk_probs = torch.softmax(topk_logits, dim=-1)
        topk_entropy = -(topk_probs * torch.log(topk_probs + 1e-10)).sum(dim=-1)

        w = min(3, n_answer)
        if n_answer >= w:
            window_ent_max = entropy.unfold(0, w, 1).mean(dim=-1).max().item()
        else:
            window_ent_max = entropy.max().item()

        n_min_k = max(1, int(0.2 * n_answer))
        min_k_lps = token_lp.topk(n_min_k, largest=False).values

        half = n_answer // 2
        ent_grad = (entropy[half:].mean() - entropy[:half].mean()).item() if half > 0 else 0.0

        last_ans_hs = self._hidden[f"layer_{self.probe_layers[-1]}"][0][answer_start:seq_len].float()
        if last_ans_hs.shape[0] >= 2:
            cos_con = F.cosine_similarity(last_ans_hs[:-1], last_ans_hs[1:], dim=-1)
            consec_cos_mean = cos_con.mean().item()
        else:
            consec_cos_mean = 1.0

        uncertainty_arr = np.array(
            [
                token_lp.min().item(),
                token_lp.max().item(),
                token_lp.std().item() if n_answer > 1 else 0.0,
                entropy.max().item(),
                entropy.std().item() if n_answer > 1 else 0.0,
                torch.exp(-token_lp.mean()).item(),
                float(n_answer),
                token_lp[0].item(),
                top5.mean().item(),
                topk_entropy.mean().item(),
                topk_entropy.max().item(),
                window_ent_max,
                min_k_lps.mean().item(),
                ent_grad,
                consec_cos_mean,
            ],
            dtype=np.float32,
        )

        int_scalars = []
        cross_last_pos = seq_len - 1
        prev_hs_cross = None
        cross_layer_cos = []

        for idx in self.probe_layers:
            hs = self._hidden[f"layer_{idx}"][0]
            ans_hs = hs[answer_start:seq_len].float()

            int_scalars.append(hs[answer_start - 1].norm().item())
            int_scalars.append(ans_hs.norm(dim=-1).mean().item())
            int_scalars.append(ans_hs.norm(dim=-1).max().item())
            int_scalars.append(ans_hs.norm(dim=-1).std().item())

            ans_inp = hs[answer_start - 1 : seq_len - 1].unsqueeze(0)
            with torch.no_grad():
                ll = self.model.lm_head(self.model.model.norm(ans_inp)).float()
            ll_p = torch.softmax(ll[0], dim=-1)
            ll_e = -(ll_p * torch.log(ll_p + 1e-10)).sum(dim=-1)
            int_scalars.append(ll_e.mean().item())
            int_scalars.append(ll_e.max().item())

            cur_cross = hs[cross_last_pos].detach().float().clone()
            if prev_hs_cross is not None:
                cos = F.cosine_similarity(
                    prev_hs_cross.unsqueeze(0),
                    cur_cross.unsqueeze(0),
                    dim=-1,
                ).item()
                cross_layer_cos.append(cos)
            prev_hs_cross = cur_cross

        probe_vecs = []
        for idx in PROBE_VEC_LAYERS:
            hs = self._hidden[f"layer_{idx}"][0]
            ans_hs = hs[answer_start:seq_len].float()
            vec = torch.cat(
                [
                    ans_hs.mean(dim=0),
                    ans_hs[-1],
                    hs[answer_start - 1],
                ],
                dim=-1,
            ).cpu().numpy()
            probe_vecs.append(vec)
        probe_vector = np.concatenate(probe_vecs)

        internal_scalar_arr = np.array(int_scalars, dtype=np.float32)

        res_dyn_vec = np.array([], dtype=np.float32)
        if self.use_residual_dynamics:
            res_dyn_vec = compute_residual_dynamics(
                self._hidden, self.probe_layers, answer_start, seq_len
            )

        llkl_vec = np.array([], dtype=np.float32)
        if self.use_logit_lens_kl:
            llkl_vec = compute_logit_lens_kl(
                self.model,
                self._hidden,
                logits,
                self.probe_layers,
                answer_start,
                seq_len,
            )

        probe_delta_vec = np.array([], dtype=np.float32)
        if self.use_probe_delta:
            probe_delta_vec = compute_probe_delta(
                self._hidden,
                answer_start,
                seq_len,
                layer_a=self.probe_layers[0],
                layer_b=self.probe_layers[-1],
            )

        self._hidden.clear()

        out: dict = {
            "uncertainty": uncertainty_arr,
            "internal_scalars": internal_scalar_arr,
            "probe_vec": probe_vector,
        }
        if self.use_cross_layer:
            out["cross_layer_cos"] = np.array(cross_layer_cos, dtype=np.float32)
        if self.use_residual_dynamics:
            out["residual_dynamics"] = res_dyn_vec
        if self.use_logit_lens_kl:
            out["logit_lens_kl"] = llkl_vec
        if self.use_probe_delta:
            out["probe_delta"] = probe_delta_vec
        return out


def preprocess(
    tokenizer,
    prompt: str,
    answer: str,
) -> tuple[torch.Tensor, int]:
    def _flat_ids(enc):
        if isinstance(enc, list):
            return enc
        ids = enc["input_ids"]
        if ids and isinstance(ids[0], list):
            return ids[0]
        return ids

    messages_prompt = [{"role": "user", "content": prompt}]
    prompt_enc = tokenizer.apply_chat_template(
        messages_prompt,
        add_generation_prompt=True,
        tokenize=True,
    )
    prompt_token_ids = _flat_ids(prompt_enc)
    answer_start_idx = len(prompt_token_ids)

    messages_full = [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": answer},
    ]
    full_enc = tokenizer.apply_chat_template(messages_full, tokenize=True)
    token_ids = _flat_ids(full_enc)
    token_ids = torch.tensor([token_ids], dtype=torch.long)
    return token_ids, answer_start_idx


def _mlp_activation(name: str) -> nn.Module:
    n = name.strip().lower()
    if n == "relu":
        return nn.ReLU()
    if n == "gelu":
        return nn.GELU()
    if n == "silu":
        return nn.SiLU()
    raise ValueError(f"unknown mlp activation: {name!r}")


class _BinaryMLP(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dims: tuple[int, ...],
        dropout: float,
        activation: str = "relu",
        use_layer_norm: bool = False,
    ):
        super().__init__()
        layers: list[nn.Module] = []
        d = in_dim
        for h in hidden_dims:
            layers.append(nn.Linear(d, h))
            if use_layer_norm:
                layers.append(nn.LayerNorm(h))
            layers.append(_mlp_activation(activation))
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            d = h
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


@torch.no_grad()
def _mlp_proba_positive(model: _BinaryMLP, X: np.ndarray, dev: torch.device) -> np.ndarray:
    model.eval()
    xb = torch.as_tensor(X, dtype=torch.float32, device=dev)
    return torch.sigmoid(model(xb)).cpu().numpy()


class LoadedClassifier:
    def __init__(
        self,
        *,
        meta: dict,
        pca: PCA | None,
        scaler: StandardScaler,
        probe_delta_pca: PCA | None,
        mlp: _BinaryMLP,
        device: torch.device,
    ):
        self.meta = meta
        self.pca = pca
        self.scaler = scaler
        self.probe_delta_pca = probe_delta_pca
        self._mlp = mlp
        self._device = device
        self.use_pca = bool(meta.get("use_pca", True))
        self.use_cross_layer = bool(meta.get("use_cross_layer", False))
        self.use_res_dyn = bool(meta.get("use_res_dyn", False))
        self.use_llkl = bool(meta.get("use_llkl", False))
        self.use_probe_delta = bool(meta.get("use_probe_delta", False))
        self.threshold = float(meta.get("threshold", 0.5))
        self.feature_names_ = list(meta.get("feature_names_", []))

    @classmethod
    def load(cls, model_root: Path | str, device: torch.device) -> LoadedClassifier:
        root = Path(model_root)
        meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
        with (root / "sklearn.pkl").open("rb") as f:
            bundle = pickle.load(f)

        mlp_cfg = meta["mlp"]
        mlp = _BinaryMLP(
            int(meta["input_dim"]),
            tuple(mlp_cfg["hidden_dims"]),
            float(mlp_cfg["dropout"]),
            activation=str(mlp_cfg.get("activation", "relu")),
            use_layer_norm=bool(mlp_cfg.get("use_layer_norm", False)),
        ).to(device)
        state = torch.load(root / "mlp_state.pt", map_location=device, weights_only=True)
        mlp.load_state_dict(state)
        mlp.eval()

        return cls(
            meta=meta,
            pca=bundle.get("pca"),
            scaler=bundle["scaler"],
            probe_delta_pca=bundle.get("probe_delta_pca"),
            mlp=mlp,
            device=device,
        )

    def _reshape(self, arr: np.ndarray) -> np.ndarray:
        return arr.reshape(1, -1) if arr.ndim == 1 else arr

    def _transform_probe(self, probe_arr: np.ndarray) -> np.ndarray:
        z = np.asarray(probe_arr, dtype=np.float32)
        if not self.use_pca:
            return z
        assert self.pca is not None
        return self.pca.transform(z)

    def _assemble(
        self,
        probe,
        internal,
        uncertainty,
        cross=None,
        res_dyn=None,
        llkl=None,
        probe_delta_pca=None,
    ) -> np.ndarray:
        parts = [probe, internal]
        if cross is not None:
            parts.append(cross)
        if res_dyn is not None:
            parts.append(res_dyn)
        if llkl is not None:
            parts.append(llkl)
        if probe_delta_pca is not None:
            parts.append(probe_delta_pca)
        parts.append(uncertainty)
        return np.hstack(parts)

    def to_X(self, features: dict) -> np.ndarray:
        cross = None
        if self.use_cross_layer:
            cross = self._reshape(features["cross_layer_cos"])
        res_dyn = self._reshape(features["residual_dynamics"]) if self.use_res_dyn else None
        llkl = self._reshape(features["logit_lens_kl"]) if self.use_llkl else None
        probe_delta_pca = None
        if self.use_probe_delta and self.probe_delta_pca is not None:
            raw = self._reshape(features["probe_delta"])
            probe_delta_pca = self.probe_delta_pca.transform(raw)
        probe_block = self._transform_probe(self._reshape(features["probe_vec"]))
        return self._assemble(
            probe_block,
            self._reshape(features["internal_scalars"]),
            self._reshape(features["uncertainty"]),
            cross,
            res_dyn,
            llkl,
            probe_delta_pca,
        )

    def predict_proba(self, features: dict) -> float:
        X_s = self.scaler.transform(self.to_X(features))
        return float(_mlp_proba_positive(self._mlp, X_s, self._device)[0])


@dataclass
class ScoringResult:
    is_hallucination: bool
    is_hallucination_proba: float
    t_model_sec: float = 0.0
    t_overhead_sec: float = 0.0
    t_total_sec: float = 0.0


class GuardianEngine:
    def __init__(
        self,
        llm_model,
        tokenizer,
        classifier: LoadedClassifier,
        *,
        max_new_tokens: int = 512,
        gen_temperature: float = 0.7,
        gen_do_sample: bool = True,
    ):
        self.model = llm_model
        self.tokenizer = tokenizer
        self.classifier = classifier
        self._device = next(llm_model.parameters()).device
        self.accumulator = FeatureAccumulator(
            llm_model,
            use_cross_layer=classifier.use_cross_layer,
            use_residual_dynamics=classifier.use_res_dyn,
            use_logit_lens_kl=classifier.use_llkl,
            use_probe_delta=classifier.use_probe_delta,
        )
        self.max_new_tokens = max_new_tokens
        self.gen_temperature = gen_temperature
        self.gen_do_sample = gen_do_sample
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    @property
    def threshold(self) -> float:
        return self.classifier.threshold

    def generate_answer(self, prompt: str) -> str:
        messages = [{"role": "user", "content": prompt.strip()}]
        input_ids = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_tensors="pt",
        )
        input_ids = input_ids.to(self._device)
        gen_kw: dict = {
            "max_new_tokens": self.max_new_tokens,
            "pad_token_id": self.tokenizer.pad_token_id,
            "use_cache": False,
        }
        if self.gen_do_sample:
            gen_kw["do_sample"] = True
            gen_kw["temperature"] = self.gen_temperature
        else:
            gen_kw["do_sample"] = False

        with torch.no_grad():
            out = self.model.generate(input_ids, **gen_kw)
        new_tokens = out[0, input_ids.shape[1] :]
        text = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        return text

    def score_batch(self, prompts: list[str], answers: list[str]) -> list[ScoringResult]:
        encoded = []
        answer_starts = []
        for prompt, answer in zip(prompts, answers):
            ids, ans_start = preprocess(self.tokenizer, prompt, answer)
            encoded.append(ids.squeeze(0))
            answer_starts.append(ans_start)

        max_len = max(e.shape[0] for e in encoded)
        input_ids = torch.zeros(len(encoded), max_len, dtype=torch.long)
        attention_mask = torch.zeros(len(encoded), max_len, dtype=torch.long)
        padded_answer_starts = []

        for i, e in enumerate(encoded):
            pad = max_len - e.shape[0]
            input_ids[i, pad:] = e
            attention_mask[i, pad:] = 1
            padded_answer_starts.append(answer_starts[i] + pad)

        input_ids = input_ids.to(self._device)
        attention_mask = attention_mask.to(self._device)

        t0 = time.perf_counter()
        with self.accumulator:
            with torch.no_grad():
                outputs = self.model(input_ids, attention_mask=attention_mask, use_cache=False)
        t_model = time.perf_counter() - t0

        saved_hidden = {k: v.clone() for k, v in self.accumulator._hidden.items()}
        saved_logits = outputs.logits.clone()
        del outputs

        results = []
        for j in range(len(prompts)):
            t1 = time.perf_counter()
            self.accumulator._hidden = {k: v[j : j + 1] for k, v in saved_hidden.items()}

            features = self.accumulator.compute_features(
                saved_logits[j : j + 1],
                input_ids[j : j + 1],
                padded_answer_starts[j],
            )
            prob = self.classifier.predict_proba(features)
            label = int(prob >= self.classifier.threshold)
            t_overhead = time.perf_counter() - t1
            results.append(
                ScoringResult(
                    is_hallucination=bool(label),
                    is_hallucination_proba=prob,
                    t_model_sec=t_model / max(len(prompts), 1),
                    t_overhead_sec=t_overhead,
                    t_total_sec=t_model / max(len(prompts), 1) + t_overhead,
                )
            )

        del saved_hidden, saved_logits
        return results

    def reply(self, prompt: str) -> tuple[str, ScoringResult]:
        answer = self.generate_answer(prompt)
        score = self.score_batch([prompt], [answer])[0]
        return answer, score


def load_gigachat(
    model_id: str,
    cache_dir: str | Path | None,
    *,
    local_dir: Path | None = None,
) -> tuple[torch.nn.Module, object]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    use_local = local_dir is not None and Path(local_dir).is_dir()
    pretrained = str(Path(local_dir).resolve()) if use_local else model_id
    kwargs: dict = {
        "torch_dtype": torch.bfloat16,
        "trust_remote_code": True,
    }
    if cache_dir and not use_local:
        kwargs["cache_dir"] = str(cache_dir)
    model = AutoModelForCausalLM.from_pretrained(
        pretrained,
        device_map="auto",
        **kwargs,
    )
    tok_kw: dict = {"trust_remote_code": True}
    if cache_dir and not use_local:
        tok_kw["cache_dir"] = str(cache_dir)
    tokenizer = AutoTokenizer.from_pretrained(pretrained, **tok_kw)
    return model, tokenizer
