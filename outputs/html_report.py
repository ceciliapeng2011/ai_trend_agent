"""Convert markdown summary to a styled HTML report."""

import re
from datetime import datetime, timezone, timedelta

import config


def _get_local_date() -> str:
    tz_offsets = {
        "Asia/Shanghai": 8, "US/Eastern": -5, "US/Pacific": -8,
        "Europe/London": 0, "UTC": 0,
    }
    offset_hours = tz_offsets.get(config.TIMEZONE, 0)
    tz = timezone(timedelta(hours=offset_hours))
    return datetime.now(tz).strftime("%Y-%m-%d")


_SECTION_ICONS = {
    "新技术": "🔬",
    "新模型与模型更新": "🤖",
    "基准测试突破": "📊",
    "趋势洞察": "📈",
    "核心要点": "💡",
}


def _inline_md(text: str) -> str:
    """Convert markdown inline formatting to HTML: **bold** and [text](url)."""
    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(
        r"\[([^\]]+)\]\((https?://[^\)]+)\)",
        r'<a href="\2" style="color:#3a5f8a;text-decoration:none;border-bottom:1px dashed #3a5f8a" target="_blank">\1</a>',
        text,
    )
    return text


def _md_to_html_body(md: str) -> str:
    """Convert the markdown summary into styled HTML content blocks."""
    lines = md.strip().split("\n")
    html_parts: list[str] = []
    in_list = False

    for line in lines:
        stripped = line.strip()

        # Section heading: ## Title
        heading_match = re.match(r"^##\s+(.+)$", stripped)
        if heading_match:
            if in_list:
                html_parts.append("</ul>")
                in_list = False
            title = heading_match.group(1).strip()
            icon = _SECTION_ICONS.get(title, "📌")
            html_parts.append(
                f'<div class="section-header">{icon} {title}</div>'
            )
            continue

        # Bullet point: - **Bold**: rest
        bullet_match = re.match(r"^[-*]\s+(.+)$", stripped)
        if bullet_match:
            if not in_list:
                html_parts.append('<ul>')
                in_list = True
            html_parts.append(f"<li>{_inline_md(bullet_match.group(1))}</li>")
            continue

        # Empty line
        if not stripped:
            if in_list:
                html_parts.append("</ul>")
                in_list = False
            continue

        # Regular paragraph
        if in_list:
            html_parts.append("</ul>")
            in_list = False
        html_parts.append(f"<p>{_inline_md(stripped)}</p>")

    if in_list:
        html_parts.append("</ul>")

    return "\n".join(html_parts)


def markdown_to_html(md: str, item_count: int) -> str:
    """Wrap the markdown summary in a full styled HTML document."""
    date_str = _get_local_date()
    body_content = _md_to_html_body(md)

    return f"""\
<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>AI 趋势情报日报 — {date_str}</title>
<style>
  body {{
    margin: 0;
    padding: 0;
    background-color: #faf8f5;
    font-family: -apple-system, "PingFang SC", "Microsoft YaHei", "Helvetica Neue", sans-serif;
    color: #2d2d2d;
    line-height: 1.7;
  }}
  .container {{
    max-width: 720px;
    margin: 32px auto;
    background: #fffefa;
    border-radius: 12px;
    box-shadow: 0 2px 16px rgba(0,0,0,0.06);
    overflow: hidden;
  }}
  .header {{
    background: linear-gradient(135deg, #3a5f8a, #5b8fb9);
    color: #fff;
    padding: 28px 32px;
  }}
  .header h1 {{
    margin: 0 0 6px 0;
    font-size: 22px;
    font-weight: 600;
    letter-spacing: 0.5px;
  }}
  .header .meta {{
    font-size: 13px;
    opacity: 0.85;
  }}
  .content {{
    padding: 24px 32px 32px;
  }}
  .section-header {{
    font-size: 17px;
    font-weight: 600;
    color: #3a5f8a;
    margin: 28px 0 12px 0;
    padding-bottom: 8px;
    border-bottom: 2px solid #e8e2d9;
  }}
  .content ul {{
    margin: 8px 0 16px 0;
    padding-left: 20px;
  }}
  .content li {{
    margin-bottom: 10px;
    font-size: 14.5px;
    color: #3a3a3a;
  }}
  .content li strong {{
    color: #2c5282;
  }}
  .content p {{
    margin: 10px 0;
    font-size: 14.5px;
    color: #3a3a3a;
  }}
  .footer {{
    text-align: center;
    padding: 16px 32px;
    font-size: 12px;
    color: #999;
    border-top: 1px solid #ede8e1;
    background: #faf8f5;
  }}
</style>
</head>
<body>
<div class="container">
  <div class="header">
    <h1>🧠 AI 趋势情报日报</h1>
    <div class="meta">{date_str} &nbsp;|&nbsp; 共处理 {item_count} 条信息 &nbsp;|&nbsp; 本地 Qwen3-8B 生成</div>
  </div>
  <div class="content">
    {body_content}
  </div>
  <div class="footer">
    AI Trend Intelligence Agent &mdash; 由 OpenVINO + Qwen3-8B + FAISS 驱动
  </div>
</div>
</body>
</html>"""
