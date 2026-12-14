# Copyright (c) 2026 Red Hat, Inc.
# SPDX-License-Identifier: Apache-2.0

import pytest

from auto_bug_fix import run_turbo
from auto_bug_fix.turbo.runner import TurboRun


def test_fix_without_write_is_rejected(tmp_path):
    with pytest.raises(SystemExit):
        run_turbo.main(
            ["--repo", str(tmp_path), "--fix", "abc123", "--model", "test-model"]
        )


def test_profile_without_models_is_rejected(tmp_path):
    with pytest.raises(SystemExit):
        run_turbo.main(
            ["--repo", str(tmp_path), "--profile", "p", "--model", "test-model"]
        )


@pytest.mark.parametrize(
    "extra",
    [
        ["--api-base", "https://example.invalid/v1"],
        ["--api-key-file", "/tmp/key"],
    ],
)
def test_models_registry_rejects_connection_flags(tmp_path, extra):
    models = tmp_path / "models.yaml"
    models.write_text(
        "default: p\nmodels:\n  p:\n    model: test-model\n",
        encoding="utf-8",
    )

    with pytest.raises(SystemExit):
        run_turbo.main(["--repo", str(tmp_path), "--models", str(models), *extra])


def test_models_registry_selects_the_default_profile(tmp_path, mocker, capsys):
    models = tmp_path / "models.yaml"
    models.write_text(
        "default: p\nmodels:\n  p:\n    model: test-model\n",
        encoding="utf-8",
    )
    resolve = mocker.patch(
        "auto_bug_fix.run_turbo.resolve_repository",
        return_value=TurboRun(
            repo=str(tmp_path),
            model="test-model",
            clean=True,
        ),
    )

    rc = run_turbo.main(["--repo", str(tmp_path), "--models", str(models), "--json"])

    assert rc == 0
    assert resolve.call_args.kwargs["model"] == "test-model"
    assert '"ok": true' in capsys.readouterr().out
