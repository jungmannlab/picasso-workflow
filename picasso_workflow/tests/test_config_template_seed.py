"""Unit tests for seeding the per-user config.yaml against a site config.

Covers the headless helpers that comment out template blocks already provided
by the site-wide (all-users) config, so the per-user file -- merged on top --
does not clobber the admin's settings.
"""

import picasso_workflow as pw

TEMPLATE = """\
Templates:
  dir: /somewhere

Confluence: # operational target
  url: https://example

SlurmLoginNodes:
  clusterA: login01

  clusterB: login02
Drivepaths:
  machine: /path
"""


def test_comment_out_commented_keys_only():
    out = pw._comment_out_template_keys(
        TEMPLATE, {"Confluence", "SlurmLoginNodes"}
    )
    lines = out.split("\n")
    # The targeted blocks are fully commented, including indented body lines.
    assert "# Confluence: # operational target" in lines
    assert "#   url: https://example" in lines
    assert "# SlurmLoginNodes:" in lines
    assert "#   clusterA: login01" in lines
    assert "#   clusterB: login02" in lines
    # A banner precedes each disabled block.
    assert any("uncomment to override" in ln for ln in lines)
    # Untouched blocks stay verbatim.
    assert "Templates:" in lines
    assert "  dir: /somewhere" in lines
    assert "Drivepaths:" in lines
    assert "  machine: /path" in lines


def test_blank_lines_within_block_preserved():
    out = pw._comment_out_template_keys(TEMPLATE, {"SlurmLoginNodes"})
    lines = out.split("\n")
    # The blank line between clusterA and clusterB stays blank (not "# ").
    i = lines.index("#   clusterA: login01")
    assert lines[i + 1] == ""  # preserved blank, part of the block
    assert lines[i + 2] == "#   clusterB: login02"


def test_block_boundary_stops_at_next_top_level_key():
    out = pw._comment_out_template_keys(TEMPLATE, {"SlurmLoginNodes"})
    # Drivepaths is the next top-level key -- it must remain active.
    assert "Drivepaths:" in out.split("\n")
    assert "# Drivepaths:" not in out.split("\n")


def test_empty_keys_returns_text_unchanged():
    assert pw._comment_out_template_keys(TEMPLATE, set()) == TEMPLATE
    assert pw._comment_out_template_keys(TEMPLATE, None) == TEMPLATE


def test_still_valid_yaml_after_commenting():
    import yaml

    out = pw._comment_out_template_keys(
        TEMPLATE, {"Confluence", "SlurmLoginNodes"}
    )
    data = yaml.safe_load(out)
    # Disabled keys are gone from the parsed result; others remain.
    assert "Confluence" not in data
    assert "SlurmLoginNodes" not in data
    assert data["Templates"] == {"dir": "/somewhere"}
    assert data["Drivepaths"] == {"machine": "/path"}


CONFLUENCE_TMPL = """\
Confluence: # operational target
  URL: ""
  Space: "~user"
  DefaultPage: ""
  Username: ""
Drivepaths:
  machine: /path
"""


def test_subkey_mode_comments_only_site_subkeys():
    # Passing the parsed site mapping (not just keys): the site sets only the
    # group-wide Confluence.URL, so just that line is commented -- the header
    # and the per-user Space/Username stay active.
    import yaml

    out = pw._comment_out_template_keys(
        CONFLUENCE_TMPL, {"Confluence": {"URL": "https://group"}}
    )
    lines = out.split("\n")
    assert "Confluence: # operational target" in lines  # header stays active
    assert '#   URL: ""' in lines
    assert '  Space: "~user"' in lines  # per-user: still active
    assert '  Username: ""' in lines
    assert any("uncomment to override" in ln for ln in lines)
    # Drivepaths untouched; URL dropped from the parsed Confluence mapping.
    data = yaml.safe_load(out)
    assert "URL" not in data["Confluence"]
    assert data["Confluence"]["Space"] == "~user"
    assert data["Drivepaths"] == {"machine": "/path"}


def test_subkey_mode_all_subkeys_comments_whole_block():
    # When the site overrides every sub-key, comment the whole block (leaving
    # the header active would parse to a null Confluence that clobbers site).
    import yaml

    out = pw._comment_out_template_keys(
        CONFLUENCE_TMPL,
        {
            "Confluence": {
                "URL": "u",
                "Space": "s",
                "DefaultPage": "d",
                "Username": "n",
            }
        },
    )
    assert "# Confluence: # operational target" in out.split("\n")
    assert "Confluence" not in (yaml.safe_load(out) or {})


def test_mapping_mode_non_overlapping_subkeys_comments_whole_block():
    # Real hostnames vs. the template's "clusterXXX" placeholder don't line up,
    # so the whole block is commented -- the placeholder must not leak through.
    tmpl = "SlurmLoginNodes:\n  clusterXXX: cluster001\n"
    out = pw._comment_out_template_keys(
        tmpl, {"SlurmLoginNodes": {"cluster001": "hpcl8001"}}
    )
    lines = out.split("\n")
    assert "# SlurmLoginNodes:" in lines
    assert "#   clusterXXX: cluster001" in lines


def test_site_config_data_reads_mapping(monkeypatch, tmp_path):
    import yaml

    site = tmp_path / "config.yaml"
    site.write_text(yaml.safe_dump({"Confluence": {"URL": "u"}}))
    monkeypatch.setattr(pw, "_site_config_path", lambda: site)
    assert pw._site_config_data() == {"Confluence": {"URL": "u"}}


def test_site_config_data_absent(monkeypatch, tmp_path):
    monkeypatch.setattr(pw, "_site_config_path", lambda: tmp_path / "no.yaml")
    assert pw._site_config_data() == {}


def test_site_config_keys_absent(monkeypatch, tmp_path):
    missing = tmp_path / "nope" / "config.yaml"
    monkeypatch.setattr(pw, "_site_config_path", lambda: missing)
    assert pw._site_config_keys() == set()


def test_site_config_keys_reads_top_level(monkeypatch, tmp_path):
    import yaml

    site = tmp_path / "config.yaml"
    site.write_text(
        yaml.safe_dump({"SlurmLoginNodes": {"a": "b"}, "Confluence": {}})
    )
    monkeypatch.setattr(pw, "_site_config_path", lambda: site)
    assert pw._site_config_keys() == {"SlurmLoginNodes", "Confluence"}


# -- allow_local_execution (site-wide-only policy) --------------------------


def test_allow_local_execution_default_true(monkeypatch, tmp_path):
    monkeypatch.setattr(
        pw, "_site_config_path", lambda: tmp_path / "none.yaml"
    )
    assert pw.allow_local_execution() is True


def test_allow_local_execution_site_false(monkeypatch, tmp_path):
    import yaml

    site = tmp_path / "config.yaml"
    site.write_text(yaml.safe_dump({"AllowLocalExecution": False}))
    monkeypatch.setattr(pw, "_site_config_path", lambda: site)
    assert pw.allow_local_execution() is False


def test_allow_local_execution_string_false(monkeypatch, tmp_path):
    import yaml

    site = tmp_path / "config.yaml"
    site.write_text(yaml.safe_dump({"AllowLocalExecution": "no"}))
    monkeypatch.setattr(pw, "_site_config_path", lambda: site)
    assert pw.allow_local_execution() is False


def test_allow_local_execution_reads_site_only(monkeypatch, tmp_path):
    # site says false; a per-user value (in merged CONFIG) must NOT override it
    import yaml

    site = tmp_path / "config.yaml"
    site.write_text(yaml.safe_dump({"AllowLocalExecution": False}))
    monkeypatch.setattr(pw, "_site_config_path", lambda: site)
    monkeypatch.setitem(pw.CONFIG, "AllowLocalExecution", True)
    assert pw.allow_local_execution() is False


def test_allow_local_execution_int_zero_disables(monkeypatch, tmp_path):
    # YAML int 0 must disable (not fall through to the allowed default)
    import yaml

    site = tmp_path / "config.yaml"
    site.write_text(yaml.safe_dump({"AllowLocalExecution": 0}))
    monkeypatch.setattr(pw, "_site_config_path", lambda: site)
    assert pw.allow_local_execution() is False
