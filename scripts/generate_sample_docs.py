"""Generate 5 realistic Code A Nova sample knowledge base PDFs for IntelliBot demos."""

from __future__ import annotations

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "sample_docs"


DOCUMENTS: dict[str, dict] = {
    "CodeANova_Employee_Handbook.pdf": {
        "title": "Code A Nova — Employee Handbook (2026 Edition)",
        "subtitle": "Workplace Standards, Working Hours, Onboarding, and Conduct",
        "sections": [
            (
                "1. Company Overview and Mission",
                [
                    "Code A Nova is an applied Artificial Intelligence and cloud software engineering company headquartered in Bengaluru, India, with distributed engineering hubs in Pune, Hyderabad, and London.",
                    "Our mission is to build reliable, transparent, and human-centered AI systems that turn unstructured enterprise data into trusted operational intelligence.",
                    "Every employee is expected to uphold four core values: Technical Rigor, Radical Ownership, Clear Documentation, and Respectful Collaboration.",
                ],
            ),
            (
                "2. Working Hours and Attendance",
                [
                    "Standard full-time employees work 40 hours per week, Monday through Friday.",
                    "Core working hours are 10:00 AM to 4:00 PM local time, Monday through Friday, with flexible start and end times outside the core window.",
                    "Team members must keep their calendar status updated and notify their reporting manager at least 2 hours before start time if taking unplanned leave.",
                    "Overtime is discouraged as a routine practice; when critical releases require weekend coverage, employees receive compensatory time off within 30 days.",
                ],
            ),
            (
                "3. Onboarding and Probation Period",
                [
                    "New full-time hires complete a 90-day onboarding and probation period guided by an assigned engineering buddy.",
                    "During Week 1, all new hires finish IT security training, set up multi-factor authentication, and submit signed compliance acknowledgments.",
                    "Performance check-ins occur at Day 30, Day 60, and Day 90. Successful completion of Day 90 confirms permanent employment status.",
                ],
            ),
            (
                "4. Code of Conduct and Ethics",
                [
                    "Code A Nova maintains a zero-tolerance policy toward harassment, discrimination, plagiarism, or unauthorized disclosure of confidential company or customer data.",
                    "Employees must disclose any external consulting or advisory engagements that could create a conflict of interest to Human Resources at hr@codeanova.com.",
                    "All source code, models, datasets, and documentation created during employment remain the intellectual property of Code A Nova unless explicitly waived in writing.",
                ],
            ),
        ],
        "table": [
            ["Department", "Contact Email", "Response SLA"],
            ["Human Resources", "hr@codeanova.com", "1 Business Day"],
            ["IT Helpdesk", "it-support@codeanova.com", "4 Business Hours"],
            ["Payroll & Finance", "payroll@codeanova.com", "2 Business Days"],
            ["Security Operations", "security@codeanova.com", "1 Hour"],
        ],
    },
    "CodeANova_IT_Security_Policy.pdf": {
        "title": "Code A Nova — IT & Information Security Policy",
        "subtitle": "Access Control, Credentials, Data Classification, and Incident Response",
        "sections": [
            (
                "1. Password and Authentication Standards",
                [
                    "All corporate accounts, VPN access, and cloud consoles require hardware or app-based multi-factor authentication (MFA). SMS-based OTP is disabled for production access.",
                    "Passwords must be at least 14 characters long, use multi-factor authentication, and be rotated every 90 days.",
                    "Employees must store credentials exclusively in the approved enterprise password manager (1Password Business). Sharing passwords over Slack, email, or plain-text files is strictly prohibited.",
                    "API keys and database connection strings must always be stored in environment variables (.env files excluded via .gitignore) or AWS Secrets Manager, never hardcoded in source repositories.",
                ],
            ),
            (
                "2. Data Classification Tiers",
                [
                    "Public: Marketing materials, published blogs, and open-source repositories approved for public release.",
                    "Internal: Employee handbooks, architecture diagrams, sprint plans, and internal wikis.",
                    "Confidential: Customer contracts, HR records, proprietary model weights, and unreleased product roadmaps. Confidential data must be encrypted at rest using AES-256 and in transit using TLS 1.3.",
                ],
            ),
            (
                "3. Incident Response and Breach Reporting",
                [
                    "Suspected phishing or security incidents must be reported to security@codeanova.com within 1 hour of discovery.",
                    "Employees who suspect laptop theft, lost badges, or accidental secret exposure must immediately notify Security Operations so sessions and tokens can be revoked within 15 minutes.",
                    "Do not attempt to investigate, delete logs, or negotiate with threat actors independently; preserve evidence and follow instructions from the Incident Commander.",
                ],
            ),
            (
                "4. Device and Endpoint Security",
                [
                    "Company-issued laptops must run full-disk encryption (BitLocker on Windows, FileVault on macOS) and automatic screen locking after 5 minutes of inactivity.",
                    "Connecting untrusted USB storage devices to corporate laptops is blocked by endpoint policy.",
                    "All operating system security patches must be installed within 7 days of release, and critical zero-day patches within 48 hours.",
                ],
            ),
        ],
        "table": [
            ["Security Control", "Required Standard", "Audit Cadence"],
            ["Password Length", "Minimum 14 characters + MFA", "Every 90 Days"],
            ["Encryption at Rest", "AES-256 full-disk / cloud", "Continuous"],
            ["Screen Auto-Lock", "5 minutes inactivity", "Weekly Check"],
            ["Incident Reporting", "Within 1 hour to security@codeanova.com", "Mandatory"],
        ],
    },
    "CodeANova_Benefits_and_Leave_Policy.pdf": {
        "title": "Code A Nova — Benefits & Leave Policy (2026)",
        "subtitle": "Paid Time Off, Parental Leave, Health Coverage, and Learning Stipends",
        "sections": [
            (
                "1. Annual Paid Leave",
                [
                    "Full-time employees receive 24 days of paid annual leave per calendar year, accrued at 2 days per month.",
                    "Up to 8 unused annual leave days may be carried forward to the following calendar year. Remaining unused days above the cap expire on December 31.",
                    "Employees should submit annual leave requests in the HR portal at least 5 business days in advance for vacations lasting 3 or more consecutive days.",
                ],
            ),
            (
                "2. Sick Leave and Wellness Days",
                [
                    "Employees are granted 12 days of paid sick leave annually, available immediately on January 1 with no waiting period.",
                    "A medical certificate is required only if sick leave exceeds 3 consecutive business days.",
                    "In addition to sick leave, every employee receives 2 paid Mental Health & Recharge Days per year.",
                ],
            ),
            (
                "3. Parental and Family Leave",
                [
                    "Primary caregivers receive 16 weeks of fully paid parental leave and secondary caregivers receive 6 weeks.",
                    "Parental leave applies equally to birth, adoption, and foster placement and may be taken continuously or split into two blocks within 12 months of the qualifying event.",
                    "Bereavement leave grants up to 5 paid days for immediate family members and 2 paid days for extended family.",
                ],
            ),
            (
                "4. Health Insurance and Learning Budget",
                [
                    "Comprehensive group health insurance covers employees, spouse, and up to two dependent children, with zero employee premium contribution and a $150 annual dental and vision allowance.",
                    "Employees receive an annual learning and development budget of $2,000 for courses, books, conferences, and certifications.",
                    "All learning reimbursements require an itemized receipt and must be submitted via Expensify within 30 days of purchase.",
                ],
            ),
        ],
        "table": [
            ["Benefit / Leave Type", "Entitlement", "Carryover / Notes"],
            ["Paid Annual Leave", "24 days / year (2 days/month)", "Max 8 days carryover"],
            ["Paid Sick Leave", "12 days / year", "Doctor note after 3 days"],
            ["Parental Leave (Primary)", "16 weeks fully paid", "Within 12 months"],
            ["Parental Leave (Secondary)", "6 weeks fully paid", "Within 12 months"],
            ["Learning & Dev Budget", "$2,000 / year", "Courses, certs, books"],
        ],
    },
    "CodeANova_Remote_Work_Guidelines.pdf": {
        "title": "Code A Nova — Remote & Hybrid Work Guidelines",
        "subtitle": "Stipends, Communication Norms, Security Abroad, and Ergonomics",
        "sections": [
            (
                "1. Hybrid and Remote Eligibility",
                [
                    "Code A Nova operates on a hybrid-first model. Engineering and Product roles may choose fully remote or hybrid attendance (2 days per week in office).",
                    "Fully remote employees are expected to attend the quarterly all-hands summit in Bengaluru or their regional hub, with travel and lodging fully covered by the company.",
                ],
            ),
            (
                "2. Home Office Setup Stipend and Reimbursements",
                [
                    "New remote employees receive a one-time home office setup stipend of $1,200 plus a $75 monthly internet reimbursement.",
                    "Eligible setup items include an ergonomic chair, standing desk converter, external 27-inch monitor, mechanical keyboard, noise-canceling headset, and webcam.",
                    "Employees may refresh ergonomic accessories every 36 months with prior manager approval.",
                ],
            ),
            (
                "3. Async Communication and Meeting Etiquette",
                [
                    "Written async updates take priority over ad-hoc meetings so distributed time zones can collaborate effectively.",
                    "Every scheduled meeting must include a written agenda in the calendar invite and finish with documented action items shared in the team Slack channel.",
                    "Wednesdays from 1:00 PM to 5:00 PM are designated as No-Meeting Focus Blocks for deep engineering work.",
                ],
            ),
            (
                "4. Working From Alternate Locations",
                [
                    "Employees may work remotely from another city or approved country for up to 30 calendar days per year with manager and HR notification at least 14 days prior.",
                    "Working from embargoed or high-risk jurisdictions listed by Legal is prohibited due to export control and data residency requirements.",
                    "Remote workers must always connect through the Code A Nova WireGuard VPN when accessing internal dashboards, Git repositories, or staging environments from public Wi-Fi.",
                ],
            ),
        ],
        "table": [
            ["Remote Perk", "Allowance", "Frequency"],
            ["Home Office Setup Stipend", "$1,200", "One-time upon joining"],
            ["Internet Reimbursement", "$75", "Monthly"],
            ["No-Meeting Focus Block", "Wednesdays 1:00 PM - 5:00 PM", "Weekly"],
            ["Temporary Work Abroad", "Up to 30 calendar days", "Annual limit"],
        ],
    },
    "CodeANova_Product_FAQ.pdf": {
        "title": "Code A Nova — IntelliCloud Platform FAQ (2026)",
        "subtitle": "Pricing Plans, SLA Guarantees, Compliance, and API Limits",
        "sections": [
            (
                "1. What is IntelliCloud?",
                [
                    "IntelliCloud is Code A Nova's enterprise RAG and document intelligence platform that lets organizations deploy private, hallucination-resistant AI assistants over PDFs, wikis, and SQL catalogs.",
                    "All customer embeddings and vector indices are isolated per tenant inside dedicated ChromaDB or managed pgvector namespaces.",
                    "Customer documents are never used to train foundation models.",
                ],
            ),
            (
                "2. Plans, Pricing, and API Rate Limits",
                [
                    "Starter Plan costs $49 per month and includes up to 500 indexed documents, 10,000 queries per month, and community email support.",
                    "Team Plan costs $249 per month and includes 5,000 indexed documents, 100,000 queries per month, SAML SSO, and 8x5 email support.",
                    "Enterprise Plan features custom annual pricing, unlimited documents, VPC deployment, dedicated GPU inference, and audit log exports.",
                ],
            ),
            (
                "3. Uptime SLA and Support Response Times",
                [
                    "IntelliCloud Enterprise guarantees a 99.95% monthly uptime SLA with 24/7 priority support and a 15-minute response time.",
                    "Team Plan targets 99.9% uptime with a 4-hour business response SLA for severity-1 outages.",
                    "Planned maintenance windows are scheduled on Sundays between 02:00 and 04:00 UTC with at least 7 days advance email notice.",
                ],
            ),
            (
                "4. Security Certifications and Compliance",
                [
                    "IntelliCloud is SOC 2 Type II certified, ISO/IEC 27001 compliant, and supports GDPR data residency in EU (Frankfurt), US (Virginia), and APAC (Mumbai) regions.",
                    "Automated PII redaction can be enabled per knowledge base to mask email addresses, phone numbers, and government IDs prior to embedding generation.",
                    "Customers can request full cryptographic deletion of all uploaded files and vector embeddings within 24 hours via the Admin Console.",
                ],
            ),
        ],
        "table": [
            ["Plan Tier", "Monthly Price", "Documents", "Uptime SLA"],
            ["Starter", "$49 / month", "500 docs", "Best Effort"],
            ["Team", "$249 / month", "5,000 docs", "99.9%"],
            ["Enterprise", "Custom Annual", "Unlimited", "99.95% (24/7, 15m resp.)"],
        ],
    },
}


def _page_chrome(canvas, doc):
    canvas.saveState()
    width, height = LETTER
    # Top accent bar
    canvas.setFillColor(colors.HexColor("#1D4ED8"))
    canvas.rect(0, height - 10, width, 10, fill=1, stroke=0)
    # Footer
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#64748B"))
    canvas.drawString(0.75 * inch, 0.45 * inch, "Code A Nova  |  IntelliBot Sample Knowledge Base (2026)")
    canvas.drawRightString(width - 0.75 * inch, 0.45 * inch, f"Page {doc.page}")
    canvas.restoreState()


def build_pdf(filename: str, spec: dict) -> Path:
    path = OUT_DIR / filename
    doc = SimpleDocTemplate(
        str(path),
        pagesize=LETTER,
        leftMargin=0.75 * inch,
        rightMargin=0.75 * inch,
        topMargin=0.8 * inch,
        bottomMargin=0.75 * inch,
        title=spec["title"],
        author="Code A Nova",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "DocTitle",
        parent=styles["Title"],
        fontSize=19,
        leading=23,
        textColor=colors.HexColor("#0F172A"),
        spaceAfter=6,
        alignment=0,
    )
    subtitle_style = ParagraphStyle(
        "DocSubtitle",
        parent=styles["Normal"],
        fontSize=10.5,
        textColor=colors.HexColor("#2563EB"),
        spaceAfter=16,
    )
    h2_style = ParagraphStyle(
        "SectionH2",
        parent=styles["Heading2"],
        fontSize=12.5,
        leading=16,
        textColor=colors.HexColor("#1E3A8A"),
        spaceBefore=12,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "BodyTextCustom",
        parent=styles["Normal"],
        fontSize=10,
        leading=14.5,
        textColor=colors.HexColor("#1E293B"),
        spaceAfter=6,
    )

    story = [
        Paragraph(spec["title"], title_style),
        Paragraph(spec["subtitle"], subtitle_style),
    ]

    for heading, paragraphs in spec["sections"]:
        story.append(Paragraph(heading, h2_style))
        for para in paragraphs:
            story.append(Paragraph(para, body_style))

    if "table" in spec:
        story.append(Spacer(1, 14))
        story.append(Paragraph("Quick Reference Summary", h2_style))
        tbl = Table(spec["table"], repeatRows=1, hAlign="LEFT")
        tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E3A8A")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 9),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#F8FAFC"), colors.white]),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                    ("PADDING", (0, 0), (-1, -1), 6),
                ]
            )
        )
        story.append(tbl)

    doc.build(story, onFirstPage=_page_chrome, onLaterPages=_page_chrome)
    return path


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for fname, spec in DOCUMENTS.items():
        out = build_pdf(fname, spec)
        print(f"Generated: {out.name} ({out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
