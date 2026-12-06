"""项目目录与原始数据完整性基础检查。"""

import os

from otc_client_analytics.config import PROJECT_ROOT, RAW_DATA_DIR, RAW_FILES


def test_project_paths_exist() -> None:
    assert PROJECT_ROOT.is_dir()
    assert RAW_DATA_DIR.is_dir()


def test_raw_files_present_and_readonly() -> None:
    for name, path in RAW_FILES.items():
        assert path.is_file(), f"缺少原始文件 {name}: {path}"
        assert not os.access(path, os.W_OK), f"原始文件不应可写: {path}"
