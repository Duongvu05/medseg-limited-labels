"""The experiment registry is generated from docs/experiment_list.md."""

from cv_prj.common import REPO_ROOT
from cv_prj.registry import expand, read_spec


def test_registry_has_unique_run_ids():
    runs = expand(read_spec(REPO_ROOT / "docs/experiment_list.md"))
    ids = [run["run_id"] for run in runs]
    assert len(ids) == len(set(ids))
    assert {"UR", "AP", "A1"} <= {run["experiment_id"] for run in runs}
