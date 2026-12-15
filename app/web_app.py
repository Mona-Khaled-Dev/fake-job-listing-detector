import os
import sys
import time
import importlib
import pandas as pd
import streamlit as st
from streamlit import runtime
from streamlit.web import cli as streamlit_cli

project_folder = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(project_folder)


model_files = {
    'Neural network': 'models.neural_network.predict',
    'Decision tree': 'models.decision_tree.predict',
    'Naive Bayes': 'models.naive_bayes.predict',
    'K-Means': 'models.k_means.predict',
}

model_material_icons = {
    'Neural network': ':material/hub:',
    'Decision tree': ':material/account_tree:',
    'Naive Bayes': ':material/bar_chart:',
    'K-Means': ':material/bubble_chart:',
}

model_svg_icons = {
    'Neural network': (
        '<svg class="line-icon" viewBox="0 0 24 24"><path d="M5 6 L12 4 M5 6 L12 12 M5 6 L12 20 M5 18 L12 4 '
        'M5 18 L12 12 M5 18 L12 20 M12 4 L19 12 M12 12 L19 12 M12 20 L19 12"/>'
        '<circle cx="5" cy="6" r="1.8"/><circle cx="5" cy="18" r="1.8"/><circle cx="12" cy="4" r="1.8"/>'
        '<circle cx="12" cy="12" r="1.8"/><circle cx="12" cy="20" r="1.8"/><circle cx="19" cy="12" r="1.8"/></svg>'),
    'Decision tree': (
        '<svg class="line-icon" viewBox="0 0 24 24"><path d="M12 6 L6 12 M12 6 L18 12 M6 12 L3.5 19 M6 12 L8.5 19 '
        'M18 12 L18 19"/><rect x="9.5" y="2.5" width="5" height="4" rx="1"/><circle cx="6" cy="12" r="2.2"/>'
        '<circle cx="18" cy="12" r="2.2"/><circle cx="3.5" cy="19.5" r="1.8"/><circle cx="8.5" cy="19.5" r="1.8"/>'
        '<circle cx="18" cy="19.5" r="1.8"/></svg>'),
    'Naive Bayes': (
        '<svg class="line-icon" viewBox="0 0 24 24"><path d="M3 21 H21"/><rect x="4.5" y="13" width="4" height="8" rx="1"/>'
        '<rect x="10" y="8" width="4" height="13" rx="1"/><rect x="15.5" y="3.5" width="4" height="17.5" rx="1"/></svg>'),
    'K-Means': (
        '<svg class="line-icon" viewBox="0 0 24 24">'
        '<circle cx="7" cy="7" r="2.5"/><circle cx="16" cy="6" r="1.5"/>'
        '<circle cx="10" cy="15" r="2"/><circle cx="18" cy="16" r="2.5"/>'
        '<circle cx="5" cy="18" r="1.5"/><circle cx="13" cy="20" r="1.5"/>'
        '</svg>'),
}

shield_check_icon = (
    '<svg viewBox="0 0 24 24"><path class="shield" d="M12 2 L20 5 V11 C20 16.5 16.6 20.7 12 22 '
    'C7.4 20.7 4 16.5 4 11 V5 Z"/><path class="mark" d="M8.5 12.2 L11 14.8 L15.8 9.4"/></svg>')

shield_alert_icon = (
    '<svg viewBox="0 0 24 24"><path class="shield" d="M12 2 L20 5 V11 C20 16.5 16.6 20.7 12 22 '
    'C7.4 20.7 4 16.5 4 11 V5 Z"/><path class="mark" d="M12 7.5 V13"/><circle class="dot" cx="12" cy="16.3" r="1.2"/></svg>')

shield_question_icon = (
    '<svg viewBox="0 0 24 24"><path class="shield" d="M12 2 L20 5 V11 C20 16.5 16.6 20.7 12 22 '
    'C7.4 20.7 4 16.5 4 11 V5 Z"/><path class="mark" d="M9.6 9.4 C9.6 7.9 10.7 7 12 7 C13.4 7 14.4 7.9 14.4 9.2 '
    'C14.4 11 12 11.2 12 13.2"/><circle class="dot" cx="12" cy="16.3" r="1.2"/></svg>')

warning_icon = (
    '<svg class="chip-icon" viewBox="0 0 24 24"><path d="M12 3 L22 20 H2 Z"/><path d="M12 9.5 V14"/>'
    '<circle cx="12" cy="17" r="0.9"/></svg>')

all_clear_icon = (
    '<svg class="chip-icon" viewBox="0 0 24 24"><circle cx="12" cy="12" r="9.5"/><path d="M7.8 12.3 L10.6 15 L16.3 9.3"/></svg>')

posting_icon = (
    '<svg class="title-icon" viewBox="0 0 24 24"><rect x="4" y="2.5" width="16" height="19" rx="2.5"/>'
    '<path d="M8 7.5 H16 M8 11.5 H16 M8 15.5 H13"/></svg>')

details_icon = (
    '<svg class="title-icon" viewBox="0 0 24 24"><path d="M4 6 H20 M4 12 H20 M4 18 H20"/>'
    '<circle cx="9" cy="6" r="2.2"/><circle cx="15" cy="12" r="2.2"/><circle cx="8" cy="18" r="2.2"/></svg>')

waiting_icon = (
    '<svg class="waiting-icon" viewBox="0 0 48 48"><circle class="waiting-track" cx="24" cy="24" r="19"/>'
    '<circle class="waiting-spinner" cx="24" cy="24" r="19"/><path class="waiting-hands" d="M24 15 V24 L30 28"/></svg>')

hero_art = (
    '<svg class="hero-art" viewBox="0 0 420 260">'
    '<defs>'
    '<linearGradient id="scanGradient" x1="0" y1="0" x2="0" y2="1">'
    '<stop offset="0" stop-color="#34d399" stop-opacity="0"/>'
    '<stop offset="1" stop-color="#34d399" stop-opacity="0.55"/></linearGradient>'
    '<linearGradient id="shieldGradient" x1="0" y1="0" x2="1" y2="1">'
    '<stop offset="0" stop-color="#34d399"/><stop offset="1" stop-color="#0ea5e9"/></linearGradient>'
    '<clipPath id="cardClip"><rect x="120" y="28" width="180" height="212" rx="16"/></clipPath>'
    '</defs>'
    '<g class="network">'
    '<path class="network-line" d="M28 150 L70 120 L112 160 M28 150 L60 205 L112 160 M70 120 L60 205 '
    'M60 205 L100 238"/>'
    '<circle class="network-node node-1" cx="28" cy="150" r="5"/>'
    '<circle class="network-node node-2" cx="70" cy="120" r="6"/>'
    '<circle class="network-node node-3" cx="60" cy="205" r="5"/>'
    '<circle class="network-node node-4" cx="100" cy="238" r="4"/>'
    '</g>'
    '<rect x="158" y="44" width="180" height="200" rx="16" class="back-card"/>'
    '<g clip-path="url(#cardClip)">'
    '<rect x="120" y="28" width="180" height="212" rx="16" class="front-card"/>'
    '<circle cx="148" cy="60" r="14" class="card-logo"/>'
    '<path d="M142 58 H154 V66 H142 Z M145.5 58 V55.5 H150.5 V58" class="card-logo-mark"/>'
    '<rect x="170" y="50" width="104" height="9" rx="4.5" class="card-title"/>'
    '<rect x="170" y="65" width="68" height="7" rx="3.5" class="card-subtitle"/>'
    '<rect x="136" y="96" width="148" height="7" rx="3.5" class="card-line"/>'
    '<rect x="136" y="110" width="132" height="7" rx="3.5" class="card-line"/>'
    '<rect x="132" y="121" width="128" height="15" rx="5" class="card-flag"/>'
    '<rect x="136" y="125" width="118" height="7" rx="3.5" class="card-flag-text"/>'
    '<rect x="136" y="142" width="140" height="7" rx="3.5" class="card-line"/>'
    '<rect x="136" y="156" width="96" height="7" rx="3.5" class="card-line"/>'
    '<rect x="136" y="178" width="120" height="7" rx="3.5" class="card-line"/>'
    '<rect x="136" y="206" width="48" height="16" rx="8" class="card-tag-green"/>'
    '<rect x="190" y="206" width="56" height="16" rx="8" class="card-tag-blue"/>'
    '<rect x="120" y="-10" width="180" height="40" class="scan-band" fill="url(#scanGradient)"/>'
    '</g>'
    '<g class="magnifier">'
    '<circle cx="318" cy="168" r="38" class="magnifier-glass"/>'
    '<path d="M345 195 L378 228" class="magnifier-handle"/>'
    '</g>'
    '<g class="hero-shield">'
    '<path d="M362 30 L392 41 V64 C392 84 380 99 362 104 C344 99 332 84 332 64 V41 Z" fill="url(#shieldGradient)"/>'
    '<path d="M349 66 L358 75 L376 55" class="hero-shield-check"/>'
    '</g>'
    '<circle cx="104" cy="44" r="3" class="sparkle sparkle-1"/>'
    '<circle cx="402" cy="146" r="2.5" class="sparkle sparkle-2"/>'
    '<circle cx="318" cy="20" r="2" class="sparkle sparkle-3"/>'
    '</svg>')

text_fields = ['title', 'location', 'company_profile', 'description', 'requirements',
               'benefits', 'industry', 'function']
dropdown_fields = ['employment_type', 'required_experience', 'required_education']
yes_no_fields = ['telecommuting', 'has_company_logo', 'has_questions']

dropdown_options = {
    'employment_type': ['', 'Full-time', 'Part-time', 'Contract', 'Temporary', 'Other'],
    'required_experience': ['', 'Internship', 'Entry level', 'Associate', 'Mid-Senior level',
                            'Director', 'Executive', 'Not Applicable'],
    'required_education': ['', 'High School or equivalent', 'Some High School Coursework',
                           'Some College Coursework Completed', 'Associate Degree',
                           "Bachelor's Degree", "Master's Degree", 'Doctorate', 'Certification',
                           'Vocational', 'Vocational - Degree', 'Vocational - HS Diploma',
                           'Professional', 'Unspecified'],
}

scam_example = {
    'title': 'Data Entry Clerk - Work From Home - Earn $5000/week',
    'location': 'US, TX, Houston',
    'description': 'No experience needed! Earn money fast from home. Send your bank details '
                   'and a small registration fee to get started today.',
    'employment_type': 'Part-time',
    'telecommuting': True,
}

real_example = {
    'title': 'Junior Software Engineer',
    'location': 'GB, LND, London',
    'company_profile': 'We are a 200-person fintech company building payment systems for banks in Europe.',
    'description': 'You will join the backend team working on our Python and PostgreSQL services, '
                   'write tests and take part in code reviews.',
    'requirements': 'BSc in Computer Science or similar. Experience with Python and SQL.',
    'benefits': 'Private health insurance, 25 days holiday, learning budget.',
    'employment_type': 'Full-time',
    'required_experience': 'Entry level',
    'required_education': "Bachelor's Degree",
    'industry': 'Financial Services',
    'function': 'Engineering',
    'has_company_logo': True,
    'has_questions': True,
}

page_style = """
<style>
:root {
    --page-background: radial-gradient(circle at 8% 0%, rgba(16, 185, 129, 0.10), transparent 38%),
                       radial-gradient(circle at 95% 8%, rgba(14, 165, 233, 0.10), transparent 40%),
                       #f6f9fb;
    --sidebar-background: #eef4f3;
    --box-background: #ffffff;
    --box-border: #dbe5e3;
    --card-background: #ffffff;
    --card-text: #0f172a;
    --card-border: #dbe5e3;
    --muted-text: #64748b;
    --icon-color: #0d9488;
    --ring-track: #e2ece9;
    --not-ready-light: #f1f5f4;
    --not-ready-dark: #e2ece9;
    --fake-background: linear-gradient(135deg, #fef2f2, #fee2e2);
    --fake-text: #991b1b;
    --real-background: linear-gradient(135deg, #ecfdf5, #d1fae5);
    --real-text: #065f46;
    --mixed-background: linear-gradient(135deg, #fffbeb, #fef3c7);
    --mixed-text: #92400e;
    --warning-background: #fff7ed;
    --warning-text: #7c2d12;
    --no-warning-background: #ecfdf5;
    --no-warning-text: #065f46;
    --status-ready: #059669;
    --status-not-ready: #d97706;
}
.stApp { background: var(--page-background) !important; transition: background 0.4s ease; }
[data-testid="stHeader"] { background: transparent !important; }
[data-testid="stSidebar"] { background: var(--sidebar-background) !important; }

@keyframes moveGradient {
    0% { background-position: 0 0, 0% 50%; }
    50% { background-position: 0 0, 100% 50%; }
    100% { background-position: 0 0, 0% 50%; }
}
@keyframes popIn {
    from { opacity: 0; transform: scale(0.94) translateY(12px); }
    to { opacity: 1; transform: none; }
}
@keyframes slideUp {
    from { opacity: 0; transform: translateY(24px); }
    to { opacity: 1; transform: none; }
}
@keyframes drawRing {
    from { stroke-dashoffset: 326.7; }
}
@keyframes pulseRed {
    0%, 100% { box-shadow: 0 0 0 0 rgba(239, 68, 68, 0.40); }
    50% { box-shadow: 0 0 0 14px rgba(239, 68, 68, 0); }
}
@keyframes pulseGreen {
    0%, 100% { box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.40); }
    50% { box-shadow: 0 0 0 14px rgba(16, 185, 129, 0); }
}
@keyframes pulseAmber {
    0%, 100% { box-shadow: 0 0 0 0 rgba(245, 158, 11, 0.40); }
    50% { box-shadow: 0 0 0 14px rgba(245, 158, 11, 0); }
}
@keyframes shimmer {
    from { background-position: -400px 0; }
    to { background-position: 400px 0; }
}
@keyframes float {
    0%, 100% { transform: translateY(0); }
    50% { transform: translateY(-10px); }
}
@keyframes scan {
    0% { transform: translateY(0); }
    50% { transform: translateY(210px); }
    100% { transform: translateY(0); }
}
@keyframes twinkle {
    0%, 100% { opacity: 0.35; transform: scale(0.8); }
    50% { opacity: 1; transform: scale(1.2); }
}
@keyframes spin {
    to { transform: rotate(360deg); }
}
@keyframes drawCheck {
    from { stroke-dashoffset: 40; }
    to { stroke-dashoffset: 0; }
}

.hero {
    position: relative;
    overflow: hidden;
    background-image:
        radial-gradient(rgba(255, 255, 255, 0.07) 1px, transparent 1px),
        linear-gradient(120deg, #052e2b, #065f46, #0f766e, #0c4a6e, #065f46);
    background-size: 22px 22px, 300% 300%;
    animation: moveGradient 14s ease infinite;
    border-radius: 26px;
    padding: 34px 40px;
    margin-bottom: 26px;
    box-shadow: 0 26px 50px -26px rgba(6, 95, 70, 0.75);
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 24px;
}
.hero-text { max-width: 560px; }
.hero-badge {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: rgba(52, 211, 153, 0.16);
    border: 1px solid rgba(52, 211, 153, 0.35);
    color: #a7f3d0;
    padding: 5px 12px;
    border-radius: 999px;
    font-size: 0.8rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
}
.hero-badge-dot { width: 8px; height: 8px; border-radius: 50%; background: #34d399; animation: twinkle 1.8s ease-in-out infinite; }
.hero h1 { color: #ffffff !important; font-size: 2.6rem; line-height: 1.1; margin: 14px 0 0 0; padding: 0; }
.hero h1, .hero h1 * { color: #ffffff !important; }
.hero h1 .hero-accent { color: #6ee7b7 !important; }
.hero p { color: rgba(236, 253, 245, 0.82); font-size: 1.08rem; margin: 12px 0 0 0; }
.hero-pills { display: flex; gap: 10px; margin-top: 20px; flex-wrap: wrap; }
.hero-pill {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: rgba(255, 255, 255, 0.10);
    color: #ecfdf5;
    padding: 7px 14px;
    border-radius: 999px;
    font-size: 0.88rem;
    border: 1px solid rgba(255, 255, 255, 0.20);
}
.hero-pill .line-icon { width: 18px; height: 18px; stroke: #6ee7b7; }
.hero-art { width: 400px; max-width: 42%; flex-shrink: 0; overflow: visible; }
@media (max-width: 1100px) { .hero-art { display: none; } }

.hero-art .back-card { fill: rgba(255, 255, 255, 0.10); stroke: rgba(255, 255, 255, 0.18); transform: rotate(5deg); transform-origin: 248px 144px; }
.hero-art .front-card { fill: #ffffff; }
.hero-art .card-logo { fill: #d1fae5; }
.hero-art .card-logo-mark { fill: none; stroke: #059669; stroke-width: 2; stroke-linejoin: round; }
.hero-art .card-title { fill: #0f172a; opacity: 0.85; }
.hero-art .card-subtitle { fill: #94a3b8; }
.hero-art .card-line { fill: #e2e8f0; }
.hero-art .card-flag { fill: #fee2e2; }
.hero-art .card-flag-text { fill: #f87171; }
.hero-art .card-tag-green { fill: #d1fae5; }
.hero-art .card-tag-blue { fill: #dbeafe; }
.hero-art .scan-band { animation: scan 4.5s ease-in-out infinite; }
.hero-art .magnifier { animation: float 4s ease-in-out infinite; }
.hero-art .magnifier-glass { fill: rgba(167, 243, 208, 0.18); stroke: #ecfdf5; stroke-width: 7; }
.hero-art .magnifier-handle { stroke: #ecfdf5; stroke-width: 12; stroke-linecap: round; }
.hero-art .hero-shield { animation: float 5s ease-in-out 0.8s infinite; filter: drop-shadow(0 8px 14px rgba(0, 0, 0, 0.25)); }
.hero-art .hero-shield-check { fill: none; stroke: #ffffff; stroke-width: 6; stroke-linecap: round; stroke-linejoin: round;
    stroke-dasharray: 40; animation: drawCheck 1.2s ease-out 0.4s both; }
.hero-art .network-line { fill: none; stroke: rgba(167, 243, 208, 0.35); stroke-width: 2; }
.hero-art .network-node { fill: #5eead4; transform-box: fill-box; transform-origin: center; animation: twinkle 2.4s ease-in-out infinite; }
.hero-art .node-2 { fill: #38bdf8; animation-delay: 0.6s; }
.hero-art .node-3 { animation-delay: 1.2s; }
.hero-art .node-4 { fill: #38bdf8; animation-delay: 1.8s; }
.hero-art .sparkle { fill: #a7f3d0; transform-box: fill-box; transform-origin: center; animation: twinkle 2s ease-in-out infinite; }
.hero-art .sparkle-2 { animation-delay: 0.7s; }
.hero-art .sparkle-3 { animation-delay: 1.4s; }

.line-icon { fill: none; stroke: currentColor; stroke-width: 1.7; stroke-linecap: round; stroke-linejoin: round; }
.title-icon { width: 24px; height: 24px; fill: none; stroke: var(--icon-color); stroke-width: 1.8;
    stroke-linecap: round; stroke-linejoin: round; }
.section-title { display: flex; align-items: center; gap: 10px; font-size: 1.2rem; font-weight: 700; margin: 4px 0 10px 0; }

.sidebar-model { display: flex; align-items: center; gap: 10px; margin: 6px 0; font-weight: 600; }
.sidebar-model .line-icon { width: 20px; height: 20px; color: var(--icon-color); }
.status-ready { color: var(--status-ready) !important; font-weight: 600; margin-left: auto; font-size: 0.85rem; }
.status-not-ready { color: var(--status-not-ready) !important; font-weight: 600; margin-left: auto; font-size: 0.85rem; }

.st-key-posting_box, .st-key-details_box, .st-key-completeness_box {
    background: var(--box-background);
    border-color: var(--box-border) !important;
    border-radius: 18px !important;
    transition: box-shadow 0.25s ease;
}
.st-key-posting_box:hover, .st-key-details_box:hover, .st-key-completeness_box:hover {
    box-shadow: 0 14px 32px -18px rgba(13, 148, 136, 0.55);
}

.stButton button[kind="primary"] {
    background-image: linear-gradient(90deg, #059669, #0d9488, #0284c7, #059669);
    background-size: 300% 100%;
    animation: moveGradient 8s ease infinite;
    border: none;
    border-radius: 14px;
    padding: 14px 0;
    font-size: 1.1rem;
    font-weight: 700;
    transition: transform 0.15s ease, box-shadow 0.15s ease;
}
.stButton button[kind="primary"]:hover {
    transform: translateY(-2px);
    box-shadow: 0 16px 30px -14px rgba(13, 148, 136, 0.9);
}
.stButton button[kind="secondary"] { border-radius: 999px; transition: transform 0.15s ease, border-color 0.15s ease; }
.stButton button[kind="secondary"]:hover { transform: translateY(-2px); border-color: #0d9488; color: #0d9488; }

.verdict {
    border-radius: 22px;
    padding: 24px 30px;
    margin: 10px 0 22px 0;
    display: flex;
    align-items: center;
    gap: 22px;
}
.verdict-icon svg { width: 64px; height: 64px; }
.verdict-icon .shield { stroke-width: 1.6; stroke-linejoin: round; }
.verdict-icon .mark { fill: none; stroke: #ffffff; stroke-width: 2.2; stroke-linecap: round; stroke-linejoin: round;
    stroke-dasharray: 40; animation: drawCheck 1s ease-out 0.3s both; }
.verdict-icon .dot { fill: #ffffff; }
.verdict-title { font-size: 1.9rem; font-weight: 800; }
.verdict-subtitle { font-size: 1.05rem; opacity: 0.85; }
.verdict.fake { background: var(--fake-background); border: 2px solid #ef4444; color: var(--fake-text);
    animation: popIn 0.6s ease both, pulseRed 2.4s ease-in-out 0.6s infinite; }
.verdict.fake .shield { fill: #ef4444; stroke: #dc2626; }
.verdict.real { background: var(--real-background); border: 2px solid #10b981; color: var(--real-text);
    animation: popIn 0.6s ease both, pulseGreen 2.4s ease-in-out 0.6s infinite; }
.verdict.real .shield { fill: #10b981; stroke: #059669; }
.verdict.mixed { background: var(--mixed-background); border: 2px solid #f59e0b; color: var(--mixed-text);
    animation: popIn 0.6s ease both, pulseAmber 2.4s ease-in-out 0.6s infinite; }
.verdict.mixed .shield { fill: #f59e0b; stroke: #d97706; }

.model-card {
    background: var(--card-background);
    color: var(--card-text);
    border-radius: 20px;
    padding: 22px 18px 24px 18px;
    text-align: center;
    border: 1px solid var(--card-border);
    box-shadow: 0 12px 28px -18px rgba(15, 23, 42, 0.45);
    animation: slideUp 0.6s ease both;
    transition: transform 0.2s ease;
}
.model-card:hover { transform: translateY(-6px); }
.model-name { display: flex; align-items: center; justify-content: center; gap: 8px; font-size: 1.1rem; font-weight: 700; margin-bottom: 8px; }
.model-name .line-icon { width: 22px; height: 22px; color: var(--icon-color); }
.ring-box { position: relative; width: 150px; height: 150px; margin: 6px auto; }
.ring-box svg { transform: rotate(-90deg); width: 150px; height: 150px; }
.ring-track { fill: none; stroke: var(--ring-track); stroke-width: 12; }
.ring-fill { fill: none; stroke-width: 12; stroke-linecap: round; animation: drawRing 1.5s ease-out both; }
.ring-number { position: absolute; inset: 0; display: flex; flex-direction: column; align-items: center; justify-content: center; }
.ring-percent { font-size: 1.8rem; font-weight: 800; }
.ring-caption { font-size: 0.75rem; color: var(--muted-text); }
.model-label { display: inline-block; margin-top: 8px; padding: 5px 18px; border-radius: 999px;
    font-weight: 800; letter-spacing: 1px; color: #ffffff; }
.model-card.not-ready {
    background: linear-gradient(90deg, var(--not-ready-light) 0%, var(--not-ready-dark) 50%, var(--not-ready-light) 100%);
    background-size: 800px 100%;
    animation: slideUp 0.6s ease both, shimmer 1.8s linear infinite;
    color: var(--muted-text);
}
.waiting-icon { width: 72px; height: 72px; margin: 26px 0 12px 0; }
.waiting-track { fill: none; stroke: var(--ring-track); stroke-width: 4; }
.waiting-spinner { fill: none; stroke: var(--icon-color); stroke-width: 4; stroke-linecap: round; stroke-dasharray: 30 90;
    transform-origin: 24px 24px; animation: spin 1.4s linear infinite; }
.waiting-hands { fill: none; stroke: var(--muted-text); stroke-width: 3; stroke-linecap: round; stroke-linejoin: round; }

.chip-icon { width: 22px; height: 22px; flex-shrink: 0; fill: none; stroke: currentColor; stroke-width: 2;
    stroke-linecap: round; stroke-linejoin: round; }
.warning-chip, .no-warning-chip {
    display: flex;
    align-items: center;
    gap: 12px;
    border-radius: 12px;
    padding: 12px 16px;
    margin: 8px 0;
    animation: slideUp 0.5s ease both;
}
.warning-chip { background: var(--warning-background); border-left: 5px solid #f97316; color: var(--warning-text); }
.no-warning-chip { background: var(--no-warning-background); border-left: 5px solid #10b981; color: var(--no-warning-text); }

@keyframes growBar {
    from { transform: scaleX(0); }
    to { transform: scaleX(1); }
}
.chart-card {
    background: var(--box-background);
    border: 1px solid var(--box-border);
    border-radius: 18px;
    padding: 20px 22px 16px 22px;
    margin-bottom: 22px;
    animation: slideUp 0.6s ease both;
    transition: box-shadow 0.25s ease;
}
.chart-card:hover { box-shadow: 0 14px 32px -18px rgba(13, 148, 136, 0.55); }
.chart-card .section-title { color: var(--card-text); }
.chart-subtitle { color: var(--muted-text); font-size: 0.9rem; margin: -6px 0 14px 34px; }
.bar-row { display: grid; grid-template-columns: 160px 1fr 60px; align-items: center; gap: 12px; margin: 10px 0; }
.bar-label { display: flex; align-items: center; gap: 8px; font-size: 0.9rem; color: var(--card-text);
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.bar-label .line-icon { width: 18px; height: 18px; color: var(--icon-color); flex-shrink: 0; }
.bar-track { position: relative; height: 12px; border-radius: 999px; background: var(--ring-track); }
.bar-fill { height: 100%; border-radius: 999px; background: var(--icon-color); transform-origin: left;
    animation: growBar 1.1s cubic-bezier(0.2, 0.8, 0.2, 1) both; }
.bar-fill.above { background: #ef4444; }
.bar-fill.dropped { background: var(--muted-text); opacity: 0.55; }
.bar-average { position: absolute; top: -5px; bottom: -5px; width: 2px; border-radius: 2px;
    background: var(--card-text); opacity: 0.45; }
.bar-value { text-align: right; font-weight: 700; font-size: 0.9rem; color: var(--card-text);
    font-variant-numeric: tabular-nums; }
.chart-legend { display: flex; flex-wrap: wrap; gap: 18px; margin-top: 14px; padding-top: 12px;
    border-top: 1px dashed var(--box-border); font-size: 0.8rem; color: var(--muted-text); }
.legend-swatch { display: inline-block; width: 12px; height: 12px; border-radius: 4px; margin-right: 6px; vertical-align: -1px; }
.legend-line { display: inline-block; width: 2px; height: 13px; margin-right: 6px; vertical-align: -2px;
    background: var(--card-text); opacity: 0.45; }

.stat-card {
    background: var(--card-background);
    border: 1px solid var(--card-border);
    border-radius: 20px;
    padding: 18px 20px;
    margin-bottom: 18px;
    display: flex;
    align-items: center;
    gap: 16px;
    box-shadow: 0 12px 28px -18px rgba(15, 23, 42, 0.45);
    animation: slideUp 0.6s ease both;
    transition: transform 0.2s ease;
}
.stat-card:hover { transform: translateY(-4px); }
.stat-icon { width: 50px; height: 50px; border-radius: 14px; flex-shrink: 0; display: flex; align-items: center;
    justify-content: center; background: rgba(13, 148, 136, 0.12); color: var(--icon-color); }
.stat-icon.red { background: rgba(239, 68, 68, 0.12); color: #ef4444; }
.stat-icon svg { width: 26px; height: 26px; fill: none; stroke: currentColor; stroke-width: 1.8;
    stroke-linecap: round; stroke-linejoin: round; }
.stat-number { font-size: 1.9rem; font-weight: 800; line-height: 1.1; color: var(--card-text); }
.stat-caption { font-size: 0.85rem; color: var(--muted-text); }

.info-chip { display: flex; align-items: center; gap: 12px; border-radius: 12px; padding: 12px 16px; margin: 0 0 22px 0;
    background: var(--no-warning-background); border-left: 5px solid #0d9488; color: var(--no-warning-text);
    animation: slideUp 0.5s ease both; }

.compare-table { width: 100%; border-collapse: collapse !important; border: none !important; font-size: 0.95rem; }
.compare-table th, .compare-table td { border: none !important; background: transparent !important; }
.compare-table th { text-align: right; padding: 0 14px 12px 14px !important; font-size: 0.75rem; font-weight: 700;
    letter-spacing: 0.06em; text-transform: uppercase; color: var(--muted-text) !important;
    border-bottom: 1px solid var(--box-border) !important; }
.compare-table td { text-align: right; padding: 13px 14px !important; color: var(--card-text) !important;
    border-bottom: 1px solid var(--box-border) !important; font-variant-numeric: tabular-nums; }
.compare-table th:first-child, .compare-table td:first-child { text-align: left; }
.compare-table tr:last-child td { border-bottom: none !important; }
.compare-table tbody tr { animation: slideUp 0.5s ease both; }
.compare-table tbody tr:hover td { background: rgba(13, 148, 136, 0.06) !important; }
.model-cell { display: flex; align-items: center; gap: 10px; font-weight: 700; }
.model-cell .line-icon { width: 20px; height: 20px; color: var(--icon-color); }
.mini-track { width: 100%; max-width: 110px; height: 5px; margin: 7px 0 0 auto; border-radius: 999px;
    background: var(--ring-track); overflow: hidden; }
.mini-fill { height: 100%; border-radius: 999px; background: var(--icon-color); transform-origin: left;
    animation: growBar 1s ease both; }
.best-value { color: var(--icon-color); font-weight: 800; }
.best-badge { display: inline-block; margin-right: 6px; padding: 1px 7px; border-radius: 999px; font-size: 0.68rem;
    font-weight: 800; letter-spacing: 0.04em; color: #ffffff; background: #0d9488; vertical-align: 1px; }
.baseline-row td { color: var(--muted-text) !important; font-style: italic; }
.baseline-row .mini-fill { background: var(--muted-text); }
.verdict.winner { animation: popIn 0.6s ease both; }

.metric-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 12px; }
.metric-chip { background: var(--box-background); border: 1px solid var(--box-border); border-radius: 14px;
    padding: 14px 16px; font-size: 0.88rem; color: var(--muted-text); animation: slideUp 0.5s ease both; }
.metric-chip b { display: block; margin-bottom: 4px; font-size: 0.98rem; color: var(--card-text); }
</style>
"""


dark_mode_style = """
<style>
:root {
    --page-background: radial-gradient(circle at 8% 0%, rgba(16, 185, 129, 0.14), transparent 38%),
                       radial-gradient(circle at 95% 8%, rgba(14, 165, 233, 0.14), transparent 40%),
                       #07121c;
    --sidebar-background: #0b1a26;
    --box-background: #0e1f2d;
    --box-border: #1c3344;
    --card-background: #0e1f2d;
    --card-text: #e2e8f0;
    --card-border: #1c3344;
    --muted-text: #94a3b8;
    --icon-color: #2dd4bf;
    --ring-track: #1c3344;
    --not-ready-light: #0e1f2d;
    --not-ready-dark: #16293a;
    --fake-background: linear-gradient(135deg, rgba(239, 68, 68, 0.10), rgba(239, 68, 68, 0.22));
    --fake-text: #fca5a5;
    --real-background: linear-gradient(135deg, rgba(16, 185, 129, 0.10), rgba(16, 185, 129, 0.22));
    --real-text: #6ee7b7;
    --mixed-background: linear-gradient(135deg, rgba(245, 158, 11, 0.10), rgba(245, 158, 11, 0.22));
    --mixed-text: #fcd34d;
    --warning-background: rgba(249, 115, 22, 0.10);
    --warning-text: #fdba74;
    --no-warning-background: rgba(16, 185, 129, 0.10);
    --no-warning-text: #6ee7b7;
    --status-ready: #34d399;
    --status-not-ready: #fbbf24;
}
.stApp p, .stApp label, .stApp li, .stApp h1, .stApp h2, .stApp h3, .stApp h4,
.stApp [data-testid="stMarkdownContainer"], .stApp [data-testid="stWidgetLabel"],
.stApp [data-testid="stMetricValue"], .stApp [data-testid="stMetricLabel"],
[data-testid="stToolbar"] button, [data-testid="stSidebarCollapseButton"] button {
    color: #e2e8f0 !important;
}
.stApp [data-testid="stCaptionContainer"] { color: #94a3b8 !important; }
.stApp [data-testid="stTextInputRootElement"], .stApp [data-testid="stTextAreaRootElement"],
.stApp [data-testid="stSelectbox"] [role="group"],
.stApp [data-baseweb="input"], .stApp [data-baseweb="textarea"], .stApp [data-baseweb="select"] > div {
    background-color: #0a1824 !important;
    border-color: #1c3344 !important;
}
.stApp input, .stApp textarea { color: #f1f5f9 !important; background-color: transparent !important; }
.stApp [data-testid="stSelectbox"] button svg { fill: #e2e8f0 !important; color: #e2e8f0 !important; }
.stApp input::placeholder, .stApp textarea::placeholder { color: #4b6478 !important; }
div:has(> [role="listbox"]), [role="listbox"], [role="option"], [data-baseweb="popover"] ul, [data-baseweb="menu"] {
    background-color: #0e1f2d !important;
    color: #e2e8f0 !important;
}
[role="option"]:hover, [role="option"][data-focused], [data-baseweb="popover"] li:hover { background-color: #1c3344 !important; }
.stApp [data-testid="stExpander"] details, .stApp [data-testid="stExpander"] summary {
    background-color: #0e1f2d !important;
    border-color: #1c3344 !important;
    color: #e2e8f0 !important;
}
.stButton button[kind="secondary"] { background-color: #0e1f2d; color: #e2e8f0; border-color: #1c3344; }
.stButton button[kind="secondary"]:hover { border-color: #2dd4bf; color: #2dd4bf; }
.stApp hr { border-color: #1c3344 !important; }
[data-testid="stToast"] { background-color: #0e1f2d !important; color: #e2e8f0 !important; }
.model-card { box-shadow: 0 12px 28px -16px rgba(0, 0, 0, 0.9); }
</style>
"""


def load_models():
    ready_models = {}
    models_not_ready = []
    for model_name, module_name in model_files.items():
        try:
            model_module = importlib.import_module(module_name)
            model_module.predict_job({'title': 'Test posting'})
            ready_models[model_name] = model_module.predict_job
        except Exception:
            models_not_ready.append(model_name)
    return ready_models, models_not_ready


def clear_form():
    for field in text_fields + dropdown_fields:
        st.session_state[field] = ''
    for field in yes_no_fields:
        st.session_state[field] = False
    st.session_state['results'] = None


def load_example(example):
    clear_form()
    for field, value in example.items():
        st.session_state[field] = value


def get_job_from_form():
    job = {}
    for field in text_fields + dropdown_fields:
        job[field] = st.session_state[field]
    for field in yes_no_fields:
        job[field] = int(st.session_state[field])
    return job


def count_filled_fields():
    filled_fields = 0
    for field in text_fields + dropdown_fields + yes_no_fields:
        if st.session_state[field]:
            filled_fields += 1
    return filled_fields


def find_warning_signs(job):
    warning_signs = []
    if job['company_profile'] == '':
        warning_signs.append('<b>No company profile</b>: 17.7% of postings without one are fake (1.9% with one).')
    if job['has_company_logo'] == 0:
        warning_signs.append('<b>No company logo</b>: 15.9% of postings without one are fake (2.0% with one).')
    if job['telecommuting'] == 1:
        warning_signs.append('<b>Remote job</b>: 8.3% of remote postings are fake (4.7% of on-site ones).')
    if job['has_questions'] == 0:
        warning_signs.append('<b>No screening questions</b>: 6.8% of these postings are fake (2.8% with questions).')
    return warning_signs


def run_all_models(job, ready_models):
    results = {}
    with st.status('Analyzing the posting...', expanded=True) as status:
        st.write(':material/cleaning_services: Cleaning the posting like the training data...')
        time.sleep(0.4)
        for model_name, predict_function in ready_models.items():
            st.write(f'{model_material_icons[model_name]} Asking the {model_name.lower()}...')
            try:
                label, probability_fake = predict_function(job)
                results[model_name] = (label, float(probability_fake))
            except Exception:
                st.write(f':material/error: The {model_name.lower()} could not make a prediction.')
            time.sleep(0.4)
        status.update(label='Analysis complete', state='complete', expanded=False)
    return results


def make_hero_html():
    model_pills = ''
    for model_name in model_files:
        model_pills += f'<span class="hero-pill">{model_svg_icons[model_name]}{model_name}</span>'
    return ('<div class="hero"><div class="hero-text">'
            '<div class="hero-badge"><span class="hero-badge-dot"></span>Machine learning scam check</div>'
            '<h1>Fake Job Listing <span class="hero-accent">Detector</span></h1>'
            '<p>Paste a job posting and four machine learning models will check whether it is a scam.</p>'
            f'<div class="hero-pills">{model_pills}</div></div>'
            f'{hero_art}</div>')


def make_verdict_html(results):
    number_of_models = len(results)
    if number_of_models == 1:
        model_word = 'model thinks'
    else:
        model_word = 'models think'
    fake_votes = 0
    for label, probability_fake in results.values():
        if label == 'fake':
            fake_votes += 1

    if fake_votes * 2 > number_of_models:
        css_class, icon, title = 'fake', shield_alert_icon, 'Likely fake'
        subtitle = f'{fake_votes} of {number_of_models} {model_word} this job posting is a scam.'
    elif fake_votes * 2 == number_of_models:
        css_class, icon, title = 'mixed', shield_question_icon, 'Models disagree'
        subtitle = f'{fake_votes} of {number_of_models} {model_word} this job posting is a scam. Be careful.'
    else:
        css_class, icon, title = 'real', shield_check_icon, 'Likely real'
        subtitle = f'{number_of_models - fake_votes} of {number_of_models} {model_word} this job posting is real.'

    return (f'<div class="verdict {css_class}"><div class="verdict-icon">{icon}</div>'
            f'<div><div class="verdict-title">{title}</div>'
            f'<div class="verdict-subtitle">{subtitle}</div></div></div>')


def make_model_card_html(model_name, label, probability_fake, card_number):
    if label == 'fake':
        color = '#ef4444'
    else:
        color = '#10b981'
    ring_length = 326.7
    ring_offset = ring_length * (1 - probability_fake)
    delay = card_number * 0.15
    return (f'<div class="model-card" style="animation-delay: {delay}s">'
            f'<div class="model-name">{model_svg_icons[model_name]}{model_name}</div>'
            f'<div class="ring-box"><svg viewBox="0 0 120 120">'
            f'<circle class="ring-track" cx="60" cy="60" r="52"/>'
            f'<circle class="ring-fill" cx="60" cy="60" r="52" stroke="{color}" '
            f'stroke-dasharray="{ring_length}" stroke-dashoffset="{ring_offset}" '
            f'style="animation-delay: {delay}s"/></svg>'
            f'<div class="ring-number"><div class="ring-percent" style="color: {color}">'
            f'{probability_fake * 100:.0f}%</div><div class="ring-caption">chance of fake</div></div></div>'
            f'<div class="model-label" style="background: {color}">{label.upper()}</div></div>')


def make_not_ready_card_html(model_name, card_number):
    delay = card_number * 0.15
    return (f'<div class="model-card not-ready" style="animation-delay: {delay}s">'
            f'<div class="model-name">{model_svg_icons[model_name]}{model_name}</div>'
            f'{waiting_icon}<div>Not ready yet</div></div>')


def show_sidebar(ready_models, models_not_ready):
    with st.sidebar:
        st.toggle(':material/dark_mode: Dark mode', key='dark_mode')
        st.divider()
        st.markdown('### :material/info: About')
        st.write('Four machine learning models trained on real job postings check whether a posting is a scam.')
        metric_column_1, metric_column_2 = st.columns(2)
        metric_column_1.metric('Postings', '17,880')
        metric_column_2.metric('Fake', '4.8%')
        st.divider()
        st.markdown('### :material/model_training: Models')
        for model_name in model_files:
            if model_name in ready_models:
                status_html = '<span class="status-ready">ready</span>'
            else:
                status_html = '<span class="status-not-ready">not ready</span>'
            st.markdown(f'<div class="sidebar-model">{model_svg_icons[model_name]}{model_name}{status_html}</div>',
                        unsafe_allow_html=True)
        st.divider()
        st.markdown('### :material/route: How it works')
        st.write('1. Fill in a posting or load an example')
        st.write('2. It is cleaned like the training data')
        st.write('3. Every ready model makes a prediction')
        st.write('4. The majority decides the verdict')


def show_form():
    example_column_1, example_column_2, example_column_3, _ = st.columns([1, 1, 1, 1])
    example_column_1.button('Scam example', icon=':material/report:', on_click=load_example,
                            args=(scam_example,), width='stretch')
    example_column_2.button('Real example', icon=':material/verified:', on_click=load_example,
                            args=(real_example,), width='stretch')
    example_column_3.button('Clear', icon=':material/restart_alt:', on_click=clear_form, width='stretch')

    left_column, right_column = st.columns([3, 2], gap='large')

    with left_column:
        with st.container(border=True, key='posting_box'):
            st.markdown(f'<div class="section-title">{posting_icon}The posting</div>', unsafe_allow_html=True)
            st.text_input('Job title', key='title', placeholder='e.g. Data Entry Clerk')
            st.text_area('Company profile', key='company_profile', placeholder='About the company...')
            st.text_area('Job description', key='description', height=150, placeholder='What the job is about...')
            st.text_area('Requirements', key='requirements', placeholder='Skills and experience needed...')
            st.text_area('Benefits', key='benefits', placeholder='Salary, insurance, holidays...')

    with right_column:
        with st.container(border=True, key='details_box'):
            st.markdown(f'<div class="section-title">{details_icon}Details</div>', unsafe_allow_html=True)
            st.text_input('Location (country, state, city)', key='location', placeholder='e.g. US, TX, Houston')
            st.selectbox('Employment type', dropdown_options['employment_type'], key='employment_type',
                         format_func=lambda option: option or 'Not given')
            st.selectbox('Required experience', dropdown_options['required_experience'],
                         key='required_experience', format_func=lambda option: option or 'Not given')
            st.selectbox('Required education', dropdown_options['required_education'],
                         key='required_education', format_func=lambda option: option or 'Not given')
            st.text_input('Industry', key='industry', placeholder='e.g. Information Technology')
            st.text_input('Job function', key='function', placeholder='e.g. Engineering')
            st.toggle(':material/home_work: Remote job', key='telecommuting')
            st.toggle(':material/business: Has a company logo', key='has_company_logo')
            st.toggle(':material/quiz: Has screening questions', key='has_questions')

        with st.container(border=True, key='completeness_box'):
            filled_fields = count_filled_fields()
            total_fields = len(text_fields + dropdown_fields + yes_no_fields)
            st.progress(filled_fields / total_fields,
                        text=f'Posting completeness: {filled_fields} of {total_fields} fields filled')


def show_results(results, warning_signs):
    st.markdown('## :material/fact_check: Results')

    if len(results) == 0:
        st.warning('No model could make a prediction yet. Run the train.py files first.', icon=':material/hourglass_empty:')
        return

    st.markdown(make_verdict_html(results), unsafe_allow_html=True)

    all_card_names = list(model_files.keys())
    card_columns = st.columns(len(all_card_names))

    for card_number, model_name in enumerate(all_card_names):
        with card_columns[card_number]:
            if model_name in results:
                label, probability_fake = results[model_name]
                card_html = make_model_card_html(model_name, label, probability_fake, card_number)
            else:
                card_html = make_not_ready_card_html(model_name, card_number)
            st.markdown(card_html, unsafe_allow_html=True)

    st.write('')
    st.markdown(f'### :material/warning: Warning signs found: {len(warning_signs)}')
    if len(warning_signs) == 0:
        st.markdown(f'<div class="no-warning-chip">{all_clear_icon}None of the common warning signs were found.</div>',
                    unsafe_allow_html=True)
    for sign_number, sign in enumerate(warning_signs):
        st.markdown(f'<div class="warning-chip" style="animation-delay: {0.3 + sign_number * 0.15}s">'
                    f'{warning_icon}<div>{sign}</div></div>', unsafe_allow_html=True)
    st.caption('These numbers come from the dataset. On average, 4.8% of postings are fake.')


@st.cache_data
def load_raw_data():
    return pd.read_csv(os.path.join(project_folder, 'data', 'raw', 'fake_job_postings.csv'))


bar_chart_icon = (
    '<svg class="title-icon" viewBox="0 0 24 24"><path d="M4 20 H20"/><path d="M7 16 V11 M12 16 V6 M17 16 V9"/></svg>')

globe_icon = (
    '<svg class="title-icon" viewBox="0 0 24 24"><circle cx="12" cy="12" r="9"/>'
    '<path d="M3 12 H21 M12 3 C9 6 9 18 12 21 M12 3 C15 6 15 18 12 21"/></svg>')

missing_icon = (
    '<svg class="title-icon" viewBox="0 0 24 24"><rect x="3.5" y="4" width="17" height="16" rx="2.5"/>'
    '<path d="M3.5 9.5 H20.5 M3.5 15 H20.5 M9.5 4 V20" /><path d="M13 11.5 L17 13.5" /></svg>')

trophy_icon = (
    '<svg class="title-icon" viewBox="0 0 24 24"><path d="M8 4 H16 V9 C16 11.5 14.2 13 12 13 C9.8 13 8 11.5 8 9 Z"/>'
    '<path d="M8 6 H5 C5 8.5 6.2 9.8 8.2 10 M16 6 H19 C19 8.5 17.8 9.8 15.8 10 M12 13 V17 M8.5 20 H15.5 M9.5 17 H14.5 V20"/></svg>')

postings_stat_icon = (
    '<svg viewBox="0 0 24 24"><rect x="4" y="2.5" width="16" height="19" rx="2.5"/><path d="M8 7.5 H16 M8 11.5 H16 M8 15.5 H13"/></svg>')

fake_stat_icon = (
    '<svg viewBox="0 0 24 24"><path d="M12 3 L22 20 H2 Z"/><path d="M12 9.5 V14"/><circle cx="12" cy="17" r="0.9"/></svg>')

share_stat_icon = (
    '<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="9"/><path d="M12 3 V12 L18.5 18"/></svg>')


def fake_rate_rows(dataset, column, minimum_postings=0):
    groups = dataset.groupby(column)['fraudulent'].agg(['mean', 'count']).reset_index()
    groups = groups[groups['count'] >= minimum_postings]
    rows = []
    for _, group in groups.iterrows():
        rows.append((str(group[column]), group['mean'] * 100, int(group['count'])))
    return sorted(rows, key=lambda row: row[1], reverse=True)


def make_stat_card_html(icon, number, caption, color_class, card_number):
    return (f'<div class="stat-card" style="animation-delay: {card_number * 0.1}s">'
            f'<div class="stat-icon {color_class}">{icon}</div>'
            f'<div><div class="stat-number">{number}</div><div class="stat-caption">{caption}</div></div></div>')


def make_fake_rate_chart_html(title, subtitle, icon, rows, average_rate, card_number):
    highest = max(row[1] for row in rows + [('', average_rate, 0)]) * 1.08
    html = (f'<div class="chart-card" style="animation-delay: {card_number * 0.1}s">'
            f'<div class="section-title">{icon}{title}</div><div class="chart-subtitle">{subtitle}</div>')
    for row_number, (label, rate, postings) in enumerate(rows):
        if rate > average_rate:
            fill_class = 'above'
        else:
            fill_class = ''
        html += (f'<div class="bar-row" title="{label}: {rate:.1f}% fake ({postings:,} postings)">'
                 f'<div class="bar-label">{label}</div>'
                 f'<div class="bar-track"><div class="bar-fill {fill_class}" style="width: {rate / highest * 100:.1f}%; '
                 f'animation-delay: {0.2 + row_number * 0.06:.2f}s"></div>'
                 f'<div class="bar-average" style="left: {average_rate / highest * 100:.1f}%"></div></div>'
                 f'<div class="bar-value">{rate:.1f}%</div></div>')
    html += ('<div class="chart-legend">'
             '<span><span class="legend-swatch" style="background: #ef4444"></span>Above average</span>'
             '<span><span class="legend-swatch" style="background: var(--icon-color)"></span>Below average</span>'
             f'<span><span class="legend-line"></span>Average fake rate ({average_rate:.1f}%)</span></div></div>')
    return html


def make_missing_chart_html(dataset, card_number):
    dropped_columns = ['salary_range', 'department']
    missing = (dataset.isna().mean() * 100).sort_values(ascending=False)
    missing = missing[missing > 0]
    html = (f'<div class="chart-card" style="animation-delay: {card_number * 0.1}s">'
            f'<div class="section-title">{missing_icon}Missing values per column</div>'
            '<div class="chart-subtitle">Share of postings where the column is empty</div>')
    for row_number, (column, percent) in enumerate(missing.items()):
        if column in dropped_columns:
            fill_class, action = 'dropped', 'dropped by clean.py'
        else:
            fill_class, action = '', 'filled by clean.py'
        html += (f'<div class="bar-row" title="{column}: {percent:.1f}% missing, {action}">'
                 f'<div class="bar-label">{column}</div>'
                 f'<div class="bar-track"><div class="bar-fill {fill_class}" style="width: {percent:.1f}%; '
                 f'animation-delay: {0.2 + row_number * 0.05:.2f}s"></div></div>'
                 f'<div class="bar-value">{percent:.0f}%</div></div>')
    html += ('<div class="chart-legend">'
             '<span><span class="legend-swatch" style="background: var(--icon-color)"></span>Filled with "Unknown" or empty text</span>'
             '<span><span class="legend-swatch" style="background: var(--muted-text); opacity: 0.55"></span>'
             'Dropped by clean.py (mostly empty)</span></div></div>')
    return html


def show_data_charts():
    raw_file = os.path.join(project_folder, 'data', 'raw', 'fake_job_postings.csv')
    if not os.path.exists(raw_file):
        st.warning('data/raw/fake_job_postings.csv was not found.', icon=':material/folder_off:')
        return

    dataset = load_raw_data()
    number_of_fake = int(dataset['fraudulent'].sum())
    average_rate = number_of_fake / len(dataset) * 100

    stat_columns = st.columns(3)
    stat_columns[0].markdown(make_stat_card_html(postings_stat_icon, f'{len(dataset):,}', 'job postings', '', 0),
                             unsafe_allow_html=True)
    stat_columns[1].markdown(make_stat_card_html(fake_stat_icon, f'{number_of_fake:,}', 'fake postings', 'red', 1),
                             unsafe_allow_html=True)
    stat_columns[2].markdown(make_stat_card_html(share_stat_icon, f'{average_rate:.1f}%', 'of postings are fake', '', 2),
                             unsafe_allow_html=True)
    st.markdown(f'<div class="info-chip">{all_clear_icon}<div>Only about 1 in 20 postings is fake, so a model that '
                'always says "real" is already about 95% accurate. That is why the model comparison uses F1 and '
                'ROC AUC, not only accuracy.</div></div>', unsafe_allow_html=True)

    signals = pd.DataFrame({
        'profile': dataset['company_profile'].notna().map({True: 'Has company profile', False: 'No company profile'}),
        'logo': dataset['has_company_logo'].map({1: 'Has company logo', 0: 'No company logo'}),
        'questions': dataset['has_questions'].map({1: 'Has questions', 0: 'No questions'}),
        'remote': dataset['telecommuting'].map({1: 'Remote job', 0: 'On-site job'}),
        'fraudulent': dataset['fraudulent'],
    })
    signal_rows = []
    for column in ['profile', 'logo', 'questions', 'remote']:
        signal_rows += fake_rate_rows(signals, column)
    signal_rows = sorted(signal_rows, key=lambda row: row[1], reverse=True)

    employment_rows = fake_rate_rows(dataset.fillna({'employment_type': 'Not given'}), 'employment_type')

    countries = pd.DataFrame({'country': dataset['location'].fillna('Not given').str.split(',').str[0],
                              'fraudulent': dataset['fraudulent']})
    country_rows = fake_rate_rows(countries, 'country', minimum_postings=100)[:8]

    left_column, right_column = st.columns(2, gap='medium')
    with left_column:
        st.markdown(make_fake_rate_chart_html('Fake rate by warning sign',
                                              'Postings without a company profile or logo are fake far more often',
                                              bar_chart_icon, signal_rows, average_rate, 0), unsafe_allow_html=True)
        st.markdown(make_fake_rate_chart_html('Fake rate by country',
                                              'Countries with at least 100 postings, highest 8',
                                              globe_icon, country_rows, average_rate, 2), unsafe_allow_html=True)
    with right_column:
        st.markdown(make_fake_rate_chart_html('Fake rate by employment type',
                                              'Part-time postings are fake most often',
                                              bar_chart_icon, employment_rows, average_rate, 1), unsafe_allow_html=True)
        st.markdown(make_missing_chart_html(dataset, 3), unsafe_allow_html=True)


def make_comparison_table_html(comparison):
    metric_columns = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
    metric_names = ['Accuracy', 'Precision', 'Recall', 'F1', 'ROC AUC']
    real_models = comparison[~comparison['model'].str.contains('baseline')]

    html = '<div class="chart-card"><table class="compare-table"><thead><tr><th>Model</th>'
    for name in metric_names:
        html += f'<th>{name}</th>'
    html += '</tr></thead><tbody>'

    for row_number, (_, row) in enumerate(comparison.iterrows()):
        is_baseline = 'baseline' in row['model']
        if is_baseline:
            html += f'<tr class="baseline-row" style="animation-delay: {row_number * 0.08}s">'
            icon = ''
        else:
            html += f'<tr style="animation-delay: {row_number * 0.08}s">'
            icon = model_svg_icons.get(row['model'], '')
        html += f'<td><div class="model-cell">{icon}{row["model"]}</div></td>'
        for column in metric_columns:
            value = row[column]
            if not is_baseline and value == real_models[column].max():
                value_html = f'<span class="best-badge">BEST</span><span class="best-value">{value:.3f}</span>'
            else:
                value_html = f'{value:.3f}'
            html += (f'<td>{value_html}<div class="mini-track"><div class="mini-fill" '
                     f'style="width: {value * 100:.1f}%; animation-delay: {0.3 + row_number * 0.08:.2f}s"></div>'
                     f'</div></td>')
        html += '</tr>'
    html += '</tbody></table></div>'
    return html


def make_f1_chart_html(real_models):
    html = (f'<div class="chart-card"><div class="section-title">{bar_chart_icon}F1 score per model</div>'
            '<div class="chart-subtitle">Balances precision and recall for fake postings. Higher is better.</div>')
    for row_number, (_, row) in enumerate(real_models.sort_values('f1', ascending=False).iterrows()):
        icon = model_svg_icons.get(row['model'], '')
        html += (f'<div class="bar-row" title="{row["model"]}: F1 {row["f1"]:.3f}">'
                 f'<div class="bar-label">{icon}{row["model"]}</div>'
                 f'<div class="bar-track"><div class="bar-fill" style="width: {row["f1"] * 100:.1f}%; '
                 f'animation-delay: {0.2 + row_number * 0.08:.2f}s"></div></div>'
                 f'<div class="bar-value">{row["f1"]:.3f}</div></div>')
    html += '</div>'
    return html


def show_model_comparison():
    comparison_file = os.path.join(project_folder, 'models', 'comparison.csv')
    if not os.path.exists(comparison_file):
        st.warning('models/comparison.csv was not found. Run compare.py in the models folder '
                   '(or run_all.py) first.', icon=':material/hourglass_empty:')
        return

    comparison = pd.read_csv(comparison_file)
    real_models = comparison[~comparison['model'].str.contains('baseline')]
    best_model = real_models.sort_values('f1', ascending=False).iloc[0]

    st.markdown(f'<div class="verdict real winner"><div class="verdict-icon">{shield_check_icon}</div>'
                f'<div><div class="verdict-title">{best_model["model"]} is the best model</div>'
                f'<div class="verdict-subtitle">Highest F1 ({best_model["f1"]:.3f}) on the same test set: '
                'the 20% of postings that clean.py kept aside.</div></div></div>', unsafe_allow_html=True)

    st.markdown(f'<div class="section-title">{trophy_icon}All models side by side</div>', unsafe_allow_html=True)
    comparison = pd.concat([real_models.sort_values('f1', ascending=False),
                            comparison[comparison['model'].str.contains('baseline')]])
    st.markdown(make_comparison_table_html(comparison), unsafe_allow_html=True)

    left_column, right_column = st.columns([3, 2], gap='medium')
    with left_column:
        st.markdown(make_f1_chart_html(real_models), unsafe_allow_html=True)
    with right_column:
        st.markdown('<div class="metric-grid">'
                    '<div class="metric-chip"><b>Accuracy</b>Share of all postings labelled correctly. '
                    'Saying "real" every time already gets 95%.</div>'
                    '<div class="metric-chip"><b>Precision</b>Of the postings called fake, how many really are.</div>'
                    '<div class="metric-chip"><b>Recall</b>Of the really fake postings, how many are caught.</div>'
                    '<div class="metric-chip"><b>ROC AUC</b>How well fake postings are ranked above real ones. '
                    '0.5 is guessing, 1 is perfect.</div>'
                    '</div>', unsafe_allow_html=True)


def show_app():
    st.set_page_config(page_title='Fake Job Detector', page_icon=':material/shield:', layout='wide')
    st.markdown(page_style, unsafe_allow_html=True)
    if st.session_state.get('dark_mode', False):
        st.markdown(dark_mode_style, unsafe_allow_html=True)

    if 'title' not in st.session_state:
        clear_form()

    ready_models, models_not_ready = load_models()
    show_sidebar(ready_models, models_not_ready)

    st.markdown(make_hero_html(), unsafe_allow_html=True)

    check_tab, data_tab, comparison_tab = st.tabs([':material/search: Check a job',
                                                   ':material/insights: Data charts',
                                                   ':material/leaderboard: Model comparison'], key='current_tab')

    with check_tab:
        show_form()

        st.write('')
        if st.button('Check this job', icon=':material/search:', type='primary', width='stretch'):
            job = get_job_from_form()
            results = run_all_models(job, ready_models)
            st.session_state['results'] = (results, find_warning_signs(job))
            if len(results) > 0:
                st.toast('Analysis complete', icon=':material/task_alt:')

        if st.session_state['results'] is not None:
            results, warning_signs = st.session_state['results']
            show_results(results, warning_signs)

    with data_tab:
        show_data_charts()

    with comparison_tab:
        show_model_comparison()


if __name__ == '__main__':
    if runtime.exists():
        show_app()
    else:
        sys.argv = ['streamlit', 'run', os.path.abspath(__file__),
                    '--theme.base', 'light', '--theme.primaryColor', '#0d9488',
                    '--server.showEmailPrompt', 'false', '--browser.gatherUsageStats', 'false']
        sys.exit(streamlit_cli.main())