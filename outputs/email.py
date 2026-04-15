"""Email delivery for daily AI trend summaries (supports 163/QQ/Gmail)."""

import smtplib
from datetime import datetime, timezone, timedelta
from email.mime.text import MIMEText

import config
from utils.logger import log

# SMTP settings per provider — detected from EMAIL_USER domain
_SMTP_SERVERS = {
    "163.com":  ("smtp.163.com", 465),
    "126.com":  ("smtp.126.com", 465),
    "qq.com":   ("smtp.qq.com", 465),
    "gmail.com": ("smtp.gmail.com", 465),
}


def _get_local_date() -> str:
    """Get today's date in the configured timezone."""
    tz_offsets = {
        "Asia/Shanghai": 8,
        "US/Eastern": -5,
        "US/Pacific": -8,
        "Europe/London": 0,
        "UTC": 0,
    }
    offset_hours = tz_offsets.get(config.TIMEZONE, 0)
    tz = timezone(timedelta(hours=offset_hours))
    return datetime.now(tz).strftime("%Y-%m-%d")


def send_summary_email(html_body: str, item_count: int) -> None:
    """Send the daily AI trend summary as an HTML email.

    Automatically picks the right SMTP server based on EMAIL_USER domain.
    Uses SMTP_SSL (port 465) which works in most China networks.

    For 163.com: EMAIL_APP_PASSWORD is the 授权码 (authorization code),
    NOT your login password. Generate it at:
      163.com → 设置 → POP3/SMTP/IMAP → 开启 → 新增授权密码
    """
    date_str = _get_local_date()
    subject = f"AI 趋势情报日报 — {date_str}（{item_count} 条）"

    # Detect SMTP server from email domain
    domain = config.EMAIL_USER.split("@")[-1]
    smtp_host, smtp_port = _SMTP_SERVERS.get(domain, (f"smtp.{domain}", 465))

    msg = MIMEText(html_body, "html", "utf-8")
    msg["Subject"] = subject
    msg["From"] = config.EMAIL_USER
    msg["To"] = config.EMAIL_TO

    with smtplib.SMTP_SSL(smtp_host, smtp_port) as server:
        server.login(config.EMAIL_USER, config.EMAIL_APP_PASSWORD)
        server.send_message(msg)

    log.info(f"  [Email] Sent via {smtp_host} to {config.EMAIL_TO}: {subject}")
