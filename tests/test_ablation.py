from socialbotlab.data.ablation import generate_ablation_configs


def test_generate_ablation_configs():
    features = ["followers", "following", "tweets"]

    configs = generate_ablation_configs(features)

    assert len(configs) == 4
    assert configs[0]["excluded_feature"] is None
    assert configs[0]["selected_features"] == features

    assert configs[1]["excluded_feature"] == "followers"
    assert configs[1]["selected_features"] == [
        "following",
        "tweets",
    ]

    # Original input must remain unchanged.
    assert features == ["followers", "following", "tweets"]