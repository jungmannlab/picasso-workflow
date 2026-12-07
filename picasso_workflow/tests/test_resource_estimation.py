"""Unit tests for the SLURM resource estimator."""

from picasso_workflow import resource_estimation as re_


def test_parse_mem_gb():
    assert re_.parse_mem_gb("50GB") == 50.0
    assert re_.parse_mem_gb("50G") == 50.0
    assert re_.parse_mem_gb("512MB") == 0.5
    assert re_.parse_mem_gb("2TB") == 2048.0
    assert re_.parse_mem_gb("16") == 16.0
    assert re_.parse_mem_gb(8) == 8.0
    assert re_.parse_mem_gb("nonsense") == 0.0
    assert re_.parse_mem_gb(None) == 0.0


def test_format_mem_gb():
    assert re_.format_mem_gb(16) == "16GB"


def _single(*names):
    return [(n, {}) for n in names]


def test_single_dataset_baseline():
    est = re_.estimate_resources(
        _single(
            "load_dataset_localizations", "undrift_from_picked", "find_similar"
        ),
        [],
        channel_locs=[5_200_000],
        default_memory_gb=4,
        default_nodes=1,
        default_gpus=0,
    )
    # 4 + 1200 B/loc * 5.2M = 10.24 GB -> round up to 12
    assert est.memory_gb == 12
    assert est.nodes == 1  # not an aggregation workflow
    assert est.gpus == 0


def test_clustering_raises_memory():
    base = re_.estimate_resources(
        _single("load_dataset_localizations"),
        [],
        channel_locs=[5_200_000],
        default_memory_gb=4,
    ).memory_gb
    clustered = re_.estimate_resources(
        _single("load_dataset_localizations", "smlm_clusterer"),
        [],
        channel_locs=[5_200_000],
        default_memory_gb=4,
    ).memory_gb
    hdb = re_.estimate_resources(
        _single("load_dataset_localizations", "hdbscan"),
        [],
        channel_locs=[5_200_000],
        default_memory_gb=4,
    ).memory_gb
    assert base < clustered < hdb
    assert clustered == 20  # 4 + 3000*5.2e6/1e9 = 19.6 -> 20
    assert hdb == 32  # 4 + 5000*5.2e6/1e9 = 30 -> 32


def test_aggregation_nodes_and_memory():
    est = re_.estimate_resources(
        _single(
            "load_dataset_localizations", "find_similar", "undrift_from_picked"
        ),
        _single(
            "load_datasets_to_aggregate",
            "align_channels",
            "save_datasets_aggregated",
        ),
        channel_locs=[5_200_000, 5_200_000, 5_200_000],
        n_channels=3,
        default_memory_gb=4,
    )
    # aggregation node loads all 3 channels: 1200 * 15.6M = 18.7 GB -> 24
    assert est.memory_gb == 24
    assert est.nodes == 3  # one per dataset*channel
    assert est.gpus == 0


def test_node_cap_at_8():
    est = re_.estimate_resources(
        _single("load_dataset_localizations"),
        _single("load_datasets_to_aggregate"),
        channel_locs=[1] * 20,
        n_channels=5,  # 20 single workflows
        default_memory_gb=4,
    )
    assert est.nodes == 8


def test_gpu_requested_only_when_localizing():
    with_loc = re_.estimate_resources(
        _single("load_dataset_movie", "localize"),
        [],
        channel_locs=[1_000_000],
        default_gpus=0,
    )
    assert with_loc.gpus == 1
    without = re_.estimate_resources(
        _single("load_dataset_localizations"),
        [],
        channel_locs=[1_000_000],
        default_gpus=0,
    )
    assert without.gpus == 0
    # never drops below a config default that already asked for a GPU
    assert (
        re_.estimate_resources(
            _single("load_dataset_localizations"),
            [],
            channel_locs=[1_000_000],
            default_gpus=1,
        ).gpus
        == 1
    )


def test_memory_never_below_config_default():
    est = re_.estimate_resources(
        _single("load_dataset_localizations"),
        [],
        channel_locs=[100_000],  # tiny
        default_memory_gb=50,
    )
    assert est.memory_gb == 50  # floored at the 50 GB default, exactly


def test_render_oversampling_adds_memory():
    fov = 2048 * 2048
    plain = re_.estimate_resources(
        [("load_dataset_localizations", {}), ("render", {})],
        [],
        channel_locs=[1_000_000],
        fov_px=fov,
        pixelsize=130.0,
    )
    fine = re_.estimate_resources(
        [
            ("load_dataset_localizations", {}),
            ("render", {"fullfov_pixelsize": 13.0}),
        ],  # 10x oversampling
        [],
        channel_locs=[1_000_000],
        fov_px=fov,
        pixelsize=130.0,
    )
    assert fine.memory_gb > plain.memory_gb
    assert any("render" in n.lower() for n in fine.notes)


def test_nodes_never_below_config_default():
    # aggregation with a single dataset*channel -> raw 1, but the config
    # default of 2 nodes must floor it (contract: never below the default).
    est = re_.estimate_resources(
        _single("load_dataset_localizations"),
        _single("load_datasets_to_aggregate"),
        channel_locs=[100],
        n_channels=1,
        default_nodes=2,
    )
    assert est.nodes == 2


def test_render_map_command_does_not_crash():
    # a per-channel ("$$map", col, default) tuple for fullfov_pixelsize must be
    # skipped, not float()-ed into a TypeError.
    est = re_.estimate_resources(
        [
            ("load_dataset_localizations", {}),
            ("render", {"fullfov_pixelsize": ("$$map", "ffp", None)}),
        ],
        [],
        channel_locs=[1_000_000],
        fov_px=2048 * 2048,
        pixelsize=130.0,
    )
    assert est.memory_gb >= 8  # computed without raising


def test_nodes_from_input_count_not_dataset_times_channel():
    # 6 inputs (e.g. 2 datasets x 3 channels) -> 6 nodes, driven by the actual
    # input count, not n_datasets * n_channels (which would double-count).
    est = re_.estimate_resources(
        _single("load_dataset_localizations"),
        _single("load_datasets_to_aggregate"),
        channel_locs=[1] * 6,
        n_channels=3,
    )
    assert est.nodes == 6


def test_is_aggregation_override_sizes_multiple_nodes():
    # An aggregation run whose agg module list is empty (not yet built) must
    # still be sized as aggregation when the caller says so.
    est = re_.estimate_resources(
        _single("load_dataset_localizations"),
        [],  # empty agg modules
        channel_locs=[5_000_000, 5_000_000, 5_000_000],
        is_aggregation=True,
        n_channels=3,
    )
    assert est.nodes == 3  # one per input, not 1
    # and the aggregation memory term (all channels together) is applied
    assert est.memory_gb >= 20


def test_format_mem_gb_rounds_sub_gb_up():
    assert re_.format_mem_gb(re_.parse_mem_gb("512MB")) == "1GB"


def test_localize_stage_raises_memory_on_movie_input():
    # A movie-input workflow has no loc files yet (channel_locs=0), so without
    # the localize term it would just floor at the default and OOM in localize.
    loc = re_.estimate_resources(
        _single("load_dataset_movie", "identify", "localize"),
        [],
        channel_locs=[0],
        cores=12,
        default_memory_gb=4,
    )
    no_loc = re_.estimate_resources(
        _single("load_dataset_movie", "undrift_rcc"),
        [],
        channel_locs=[0],
        cores=12,
        default_memory_gb=4,
    )
    assert loc.memory_gb > no_loc.memory_gb
    # 4 GB base + 12 workers * 4 GB (FOV unknown -> scale 1.0) = 52
    assert loc.memory_gb == 52


def test_localize_memory_scales_with_cores():
    few = re_.estimate_resources(
        _single("load_dataset_movie", "localize"),
        [],
        channel_locs=[0],
        cores=4,
        default_memory_gb=4,
    ).memory_gb
    many = re_.estimate_resources(
        _single("load_dataset_movie", "localize"),
        [],
        channel_locs=[0],
        cores=16,
        default_memory_gb=4,
    ).memory_gb
    assert few < many


def test_localize_memory_scales_with_fov():
    small = re_.estimate_resources(
        _single("load_dataset_movie", "localize"),
        [],
        channel_locs=[0],
        fov_px=512 * 512,
        cores=12,
        default_memory_gb=4,
    ).memory_gb
    large = re_.estimate_resources(
        _single("load_dataset_movie", "localize"),
        [],
        channel_locs=[0],
        fov_px=4096 * 4096,
        cores=12,
        default_memory_gb=4,
    ).memory_gb
    assert small < large


def test_cores_irrelevant_without_localize():
    # The localize term fires only for identify/localize modules; cores must
    # not change the estimate for a clustering-only workflow.
    base = dict(
        single_modules=_single("load_dataset_localizations", "smlm_clusterer"),
        agg_modules=[],
        channel_locs=[5_200_000],
        default_memory_gb=4,
    )
    without = re_.estimate_resources(cores=None, **base).memory_gb
    with_cores = re_.estimate_resources(cores=48, **base).memory_gb
    assert without == with_cores


def test_peak_is_max_not_sum_across_modules():
    # localize (cores-scaled) and hdbscan (loc-scaled) run sequentially, so the
    # peak is the resident table + the LARGER transient, not their sum.
    est = re_.estimate_resources(
        _single("load_dataset_movie", "localize", "hdbscan"),
        [],
        channel_locs=[5_200_000],
        cores=12,
        default_memory_gb=4,
    )
    # 4 base + 6.24 resident + max(48 localize, 19.76 hdbscan) = 58.24 -> 60
    # (a sum model would give ~78).
    assert est.memory_gb == 60


def test_peak_driver_named_in_notes():
    est = re_.estimate_resources(
        _single("load_dataset_movie", "localize"),
        [],
        channel_locs=[0],
        cores=8,
        default_memory_gb=4,
    )
    assert any("Peak driven by" in n and "localize" in n for n in est.notes)


def test_clustering_emits_density_caveat():
    est = re_.estimate_resources(
        _single("load_dataset_localizations", "smlm_clusterer"),
        [],
        channel_locs=[5_200_000],
        default_memory_gb=4,
    )
    assert any("density" in n.lower() for n in est.notes)


def test_picasso_twins_classified_like_legacy():
    def mem(mod):
        return re_.estimate_resources(
            _single("load_dataset_localizations", mod),
            [],
            channel_locs=[5_200_000],
            default_memory_gb=4,
        ).memory_gb

    # neighbour-graph twins == the legacy clustering figure (20)
    assert mem("picasso_smlm_cluster") == mem("smlm_clusterer") == 20
    assert mem("picasso_density") == 20
    # heavy twin == the legacy hdbscan figure (32)
    assert mem("picasso_hdbscan") == mem("hdbscan") == 32


def test_cluster_radius_scaling_responds_to_radii():
    # Clustering memory ~ radius_xy**2 * radius_z. Bigger radii -> more memory.
    def mem(mxy, mz):
        radius = (f"$get_previous_module_result *{mxy}", "nena, nena-nm")
        radius_z = (f"$get_previous_module_result *{mz}", "nena, nena-nm")
        return re_.estimate_resources(
            [
                ("load_dataset_localizations", {}),
                (
                    "smlm_clusterer",
                    {"radius": radius, "radius_z": radius_z},
                ),
            ],
            [],
            channel_locs=[5_200_000],
            default_memory_gb=4,
        ).memory_gb

    # 2x/4x is the reference (scale 1.0) -> same as the flat/empty-params figure
    assert mem(2.0, 4.0) == 20
    # 3x/6x -> (9*6)/16 = 3.375x the clustering transient -> much larger
    assert mem(3.0, 6.0) > mem(2.0, 4.0)
    # Smaller-than-reference radii FLOOR at 1.0 -- an estimator must not
    # under-provision, so the radius term never scales the estimate *down*.
    assert mem(1.0, 2.0) == mem(2.0, 4.0) == 20


def test_cluster_radius_scale_only_for_nena_refs():
    # An absolute-nm radius is not NeNA-relative -> no scaling (flat factor).
    abs_nm = re_.estimate_resources(
        [
            ("load_dataset_localizations", {}),
            ("smlm_clusterer", {"radius": 25.0, "radius_z": 50.0}),
        ],
        [],
        channel_locs=[5_200_000],
        default_memory_gb=4,
    ).memory_gb
    assert abs_nm == 20  # same as the flat/empty-params clustering figure


def test_cluster_bytes_per_loc_config_raises_memory():
    def mem(bpl):
        return re_.estimate_resources(
            _single("load_dataset_localizations", "smlm_clusterer"),
            [],
            channel_locs=[5_200_000],
            cluster_bytes_per_loc=bpl,
            default_memory_gb=4,
        ).memory_gb

    # default (None -> 3000) == 20; a dense-lab setting pushes it well up.
    assert mem(None) == 20
    assert mem(10000) > mem(3000) == 20
    # garbage falls back to the default; a sub-base value clamps to the base
    # (no clustering add-on) -> resident table only (12).
    assert mem("nonsense") == 20
    assert mem(100) == 12
