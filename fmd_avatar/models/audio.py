import torch


def uniform_sample_audio_features(features, target_frames):
    """Sample full-clip Wav2Vec states at the video's uniform frame positions."""
    if features.ndim != 3 or features.shape[1] < 1 or target_frames < 1:
        raise ValueError(
            f"Invalid Wav2Vec features {tuple(features.shape)} or target_frames={target_frames}."
        )
    indices = (
        torch.linspace(
            0,
            features.shape[1] - 1,
            target_frames,
            device=features.device,
        )
        .round()
        .long()
    )
    return features.index_select(1, indices)


class WanS2VAudioEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        from transformers import Wav2Vec2Config, Wav2Vec2ForCTC

        config = {
            "_name_or_path": "facebook/wav2vec2-large-xlsr-53",
            "activation_dropout": 0.05,
            "apply_spec_augment": True,
            "architectures": ["Wav2Vec2ForCTC"],
            "attention_dropout": 0.1,
            "bos_token_id": 1,
            "conv_bias": True,
            "conv_dim": [512, 512, 512, 512, 512, 512, 512],
            "conv_kernel": [10, 3, 3, 3, 3, 2, 2],
            "conv_stride": [5, 2, 2, 2, 2, 2, 2],
            "ctc_loss_reduction": "mean",
            "ctc_zero_infinity": True,
            "do_stable_layer_norm": True,
            "eos_token_id": 2,
            "feat_extract_activation": "gelu",
            "feat_extract_dropout": 0.0,
            "feat_extract_norm": "layer",
            "feat_proj_dropout": 0.05,
            "final_dropout": 0.0,
            "hidden_act": "gelu",
            "hidden_dropout": 0.05,
            "hidden_size": 1024,
            "initializer_range": 0.02,
            "intermediate_size": 4096,
            "layer_norm_eps": 1e-05,
            "layerdrop": 0.05,
            "mask_channel_length": 10,
            "mask_channel_min_space": 1,
            "mask_channel_other": 0.0,
            "mask_channel_prob": 0.0,
            "mask_channel_selection": "static",
            "mask_feature_length": 10,
            "mask_feature_prob": 0.0,
            "mask_time_length": 10,
            "mask_time_min_space": 1,
            "mask_time_other": 0.0,
            "mask_time_prob": 0.05,
            "mask_time_selection": "static",
            "model_type": "wav2vec2",
            "num_attention_heads": 16,
            "num_conv_pos_embedding_groups": 16,
            "num_conv_pos_embeddings": 128,
            "num_feat_extract_layers": 7,
            "num_hidden_layers": 24,
            "pad_token_id": 0,
            "transformers_version": "4.7.0.dev0",
            "vocab_size": 33,
        }
        self.model = Wav2Vec2ForCTC(Wav2Vec2Config(**config))

    @torch.no_grad()
    def get_audio_feats_for_full_clip(
        self, input_audio, sample_rate, processor, target_frames, dtype=torch.float32, device="cpu"
    ):
        values = processor(input_audio, sampling_rate=sample_rate, return_tensors="pt").input_values
        res = self.model.wav2vec2(values.to(dtype=dtype, device=device), output_hidden_states=True)
        # Keep the normalized final state across Transformers versions.
        features = torch.cat((*res.hidden_states[:-1], res.last_hidden_state))
        features = uniform_sample_audio_features(features, target_frames)
        return features.permute(0, 2, 1).unsqueeze(0)
