"""公开 Markdown 文档自动化质量门禁：双端 LaTeX/GFM 渲染、链接有效性、表述规范与关键数字一致校验。"""

from __future__ import annotations

import re
import shutil
import subprocess
import unicodedata
from pathlib import Path

import pandas as pd

from otc_client_analytics.config import PROJECT_ROOT, REPORTS_DIR

PUBLIC_MD_FILES: tuple[Path, ...] = (
    PROJECT_ROOT / "README.md",
    PROJECT_ROOT / "README.en.md",
    PROJECT_ROOT / "docs" / "data_audit_log.md",
    PROJECT_ROOT / "docs" / "methodology_baseline.md",
    PROJECT_ROOT / "docs" / "methodology_advanced.md",
    PROJECT_ROOT / "docs" / "methodology_deepening.md",
)

CJK_PUNCT: str = "，。：；（）“”！？、【】《》"

BANNED_PHRASES: tuple[str, ...] = (
    "苹果对苹果",
    "点时",
    "人口学",
    "强性能",
    "真阴性",
    "块 6",
    "块 7",
    "块 8",
    "考卷",
    "防火墙",
    "现患",
    "空仓连击",
    "僵尸户",
    "无米之炊",
    "拍脑袋",
    "翻车",
    "实锤",
)


def test_public_markdown_github_and_vscode_latex_safety() -> None:
    """严格校验所有公开 Markdown 在 GitHub (cmark-gfm + MathJax) 与 VS Code 下均可无错渲染。"""
    issues: list[str] = []

    for path in PUBLIC_MD_FILES:
        rel = path.relative_to(PROJECT_ROOT)
        lines = path.read_text(encoding="utf-8").splitlines()
        in_code = False
        in_disp = False

        for idx, line in enumerate(lines, 1):
            stripped = line.strip()
            if stripped.startswith("```"):
                in_code = not in_code
                continue
            if in_code:
                continue

            if stripped == "$$":
                if line != "$$":
                    issues.append(f"{rel}:L{idx} 块级公式 $$ 必须顶格书写（禁止缩进或位于引用块内）")
                in_disp = not in_disp
                continue
            if in_disp:
                continue

            if "$$" in line:
                issues.append(f"{rel}:L{idx} 禁止单行 $$...$$，须拆为顶格三行块级公式")

            no_code = re.sub(r"`[^`]*`", "", line)
            if no_code.lstrip().startswith("|") and "$" in no_code:
                issues.append(f"{rel}:L{idx} Markdown 表格内禁止使用 $ 公式（GitHub 易解析失败）")
                continue

            for m in re.finditer(r"(?<!\$)\$(?!\$)([^$]+?)(?<!\$)\$(?!\$)", no_code):
                inner = m.group(1)
                start, end = m.start(), m.end()
                prev_ch = no_code[start - 1] if start > 0 else ""
                next_ch = no_code[end] if end < len(no_code) else ""

                if prev_ch in CJK_PUNCT or next_ch in CJK_PUNCT:
                    issues.append(f"{rel}:L{idx} 行内公式紧贴中文全角标点 ({prev_ch!r}, {next_ch!r}): {m.group(0)}")
                if prev_ch == "*" or next_ch == "*":
                    issues.append(f"{rel}:L{idx} 行内公式紧贴加粗星号 *: {m.group(0)}")
                if inner.count("_") >= 2 or "}_{" in inner or r"\_" in inner:
                    issues.append(f"{rel}:L{idx} 行内公式含多下划线（GitHub cmark-gfm 易误判为斜体）: {m.group(0)}")
                if inner.startswith(" ") or inner.endswith(" "):
                    issues.append(f"{rel}:L{idx} 行内公式定界符 $ 内侧禁止空格: {m.group(0)}")

            # CommonMark (cmark-gfm) 加粗 ** 左右邻接标点规则校验，防止 GitHub 上露出星号源码
            no_code_tok = re.sub(r"`[^`]*`", "CODE", line)
            for m in re.finditer(r"\*\*([^\n*]+?)\*\*", no_code_tok):
                a, b = m.start(), m.end()
                inner_b = m.group(1)
                prev_b = no_code_tok[a - 1] if a > 0 else ""
                next_b = no_code_tok[b] if b < len(no_code_tok) else ""
                first_is_p = unicodedata.category(inner_b[0])[0] in ("P", "S")
                last_is_p = unicodedata.category(inner_b[-1])[0] in ("P", "S")
                prev_ok = (not prev_b) or prev_b.isspace() or unicodedata.category(prev_b)[0] in ("P", "S")
                next_ok = (not next_b) or next_b.isspace() or unicodedata.category(next_b)[0] in ("P", "S")
                if first_is_p and not prev_ok:
                    issues.append(f"{rel}:L{idx} 加粗起始 ** 易被 GitHub 露出源码: {no_code_tok[max(0, a - 4) : b + 4]}")
                if last_is_p and not next_ok:
                    issues.append(f"{rel}:L{idx} 加粗结束 ** 易被 GitHub 露出源码: {no_code_tok[max(0, a - 4) : b + 4]}")

        if in_disp:
            issues.append(f"{rel} 存在未闭合的 $$ 块级公式")

    assert not issues, "检测到 GitHub/VS Code Markdown 渲染隐患：\n" + "\n".join(issues)


def test_public_markdown_pandoc_gfm_zero_leaks() -> None:
    """若系统安装了 pandoc，则实测 GFM + MathJax 输出中无任何裸露 ** 或 $ 源码。"""
    pandoc_bin = shutil.which("pandoc") or ("/opt/homebrew/bin/pandoc" if Path("/opt/homebrew/bin/pandoc").exists() else None)
    if pandoc_bin is None:
        return

    leaks: list[str] = []
    for path in PUBLIC_MD_FILES:
        rel = path.relative_to(PROJECT_ROOT)
        html = subprocess.check_output([pandoc_bin, "-f", "gfm", "-t", "html", "--mathjax", str(path)], text=True)
        clean = re.sub(r"<code[^>]*>.*?</code>", "", html, flags=re.DOTALL)
        clean = re.sub(r"<pre[^>]*>.*?</pre>", "", clean, flags=re.DOTALL)
        clean = re.sub(r'<span class="math[^"]*">.*?</span>', "", clean, flags=re.DOTALL)
        lb = clean.count("**")
        ld = clean.count("$")
        if lb or ld:
            leaks.append(f"{rel}: leaked_**={lb}, leaked_$={ld}")

    assert not leaks, "pandoc GFM 渲染存在裸露标记：\n" + "\n".join(leaks)


def test_public_markdown_links_and_terminology() -> None:
    """校验所有公开文档的相对文件/图片链接均存在，且不含翻译腔或不规范用语。"""
    link_errors: list[str] = []
    term_errors: list[str] = []
    link_re = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")

    for path in PUBLIC_MD_FILES:
        rel = path.relative_to(PROJECT_ROOT)
        text = path.read_text(encoding="utf-8")

        for m in link_re.finditer(text):
            target = m.group(1).strip()
            if target.startswith(("http://", "https://", "#", "mailto:")):
                continue
            target_clean = target.split("#", 1)[0]
            if not target_clean:
                continue
            resolved = (path.parent / target_clean).resolve()
            if not resolved.exists():
                link_errors.append(f"{rel} 存在失效链接: {target}")

        for idx, line in enumerate(text.splitlines(), 1):
            for phrase in BANNED_PHRASES:
                if phrase in line:
                    term_errors.append(f"{rel}:L{idx} 含禁用表述 {phrase!r}: {line.strip()[:80]}")

    assert not link_errors, "检测到失效相对链接：\n" + "\n".join(link_errors)
    assert not term_errors, "检测到不规范表述：\n" + "\n".join(term_errors)


def test_deepening_doc_headline_numbers_match_csv() -> None:
    """核验深化版文档中的核心指标数字与 reports/tables/deepening_*.csv 严格一致。"""
    doc_text = (PROJECT_ROOT / "docs" / "methodology_deepening.md").read_text(encoding="utf-8")
    ov = pd.read_csv(REPORTS_DIR / "tables" / "deepening_model_comparison_overall.csv")
    al = pd.read_csv(REPORTS_DIR / "tables" / "deepening_model_comparison_alerts.csv")

    n_1m = int(ov[ov["horizon_m"] == 1]["n_obs"].iloc[0])
    n_3m = int(ov[ov["horizon_m"] == 3]["n_obs"].iloc[0])
    m5_ll_1m = float(ov[(ov["horizon_m"] == 1) & (ov["model"] == "M5_deepening_gbdt")]["log_loss"].iloc[0])
    m5_ll_3m = float(ov[(ov["horizon_m"] == 3) & (ov["model"] == "M5_deepening_gbdt")]["log_loss"].iloc[0])
    m5_react_ap = float(
        al[(al["model"] == "M5_deepening_gbdt") & (al["task"] == "reactivate_to_active_3m")]["pr_auc"].iloc[0]
    )

    assert f"{n_1m:,}" in doc_text
    assert f"{n_3m:,}" in doc_text
    assert f"{m5_ll_1m:.4f}" in doc_text
    assert f"{m5_ll_3m:.4f}" in doc_text
    assert f"{m5_react_ap:.4f}" in doc_text
