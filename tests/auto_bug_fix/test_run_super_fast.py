# Copyright (c) 2026 Red Hat, Inc.
# SPDX-License-Identifier: Apache-2.0

import pytest

from auto_bug_fix import run_super_fast
from auto_bug_fix.super_fast.runner import SuperFastRun


def test_fix_without_write_is_rejected(tmp_path):
    with pytest.raises(SystemExit):
        run_super_fast.main(
            ["--repo", str(tmp_path), "--fix", "abc123", "--model", "test-model"]
        )


def test_profile_without_models_is_rejected(tmp_path):
    with pytest.raises(SystemExit):
        run_super_fast.main(
            ["--repo", str(tmp_path), "--profile", "p", "--model", "test-model"]
        )


def test_models_registry_selects_the_default_profile(tmp_path, mocker, capsys):
    models = tmp_path / "models.yaml"
    models.write_text(
        "default: p\nmodels:\n  p:\n    model: test-model\n",
        encoding="utf-8",
    )
    resolve = mocker.patch(
        "auto_bug_fix.run_super_fast.resolve_repository",
        return_value=SuperFastRun(
            repo=str(tmp_path),
            model="test-model",
            clean=True,
        ),
    )

    rc = run_super_fast.main(
        ["--repo", str(tmp_path), "--models", str(models), "--json"]
    )

    assert rc == 0
    assert resolve.call_args.kwargs["model"] == "test-model"
    assert '"ok": true' in capsys.readouterr().out
