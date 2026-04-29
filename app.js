/* ═══════════════════════════════════════════
   SpamShield AI — Interactive Application v2
   ═══════════════════════════════════════════ */

document.addEventListener('DOMContentLoaded', () => {
  // ── DOM References ──
  const emailInput = document.getElementById('email-input');
  const subjectInput = document.getElementById('subject-input');
  const charCount = document.getElementById('char-count');
  const wordCount = document.getElementById('word-count');
  const btnAnalyze = document.getElementById('btn-analyze');
  const btnClear = document.getElementById('btn-clear');
  const btnPaste = document.getElementById('btn-paste');
  const btnSample = document.getElementById('btn-sample');
  const btnTheme = document.getElementById('btn-theme');
  const dropZone = document.getElementById('drop-zone');
  const dropOverlay = document.getElementById('drop-overlay');

  // Results
  const verdictArea = document.getElementById('verdict-area');
  const gaugeSection = document.getElementById('gauge-section');
  const confidenceSection = document.getElementById('confidence-section');
  const insightsSection = document.getElementById('insights-section');
  const resultBadge = document.getElementById('result-badge');
  const scanOverlay = document.getElementById('scan-overlay');
  const scanLabel = document.getElementById('scan-label');
  const scanProgress = document.getElementById('scan-progress');

  // Gauge
  const gaugeFill = document.getElementById('gauge-fill');
  const gaugeNeedle = document.getElementById('gauge-needle');
  const gaugeValue = document.getElementById('gauge-value');

  // Confidence bars
  const confSpamBar = document.getElementById('conf-spam-bar');
  const confHamBar = document.getElementById('conf-ham-bar');
  const confSpam = document.getElementById('conf-spam');
  const confHam = document.getElementById('conf-ham');
  const featureChips = document.getElementById('feature-chips');

  // Token/Lemma
  const tokenPreview = document.getElementById('token-preview');
  const lemmaPreview = document.getElementById('lemma-preview');
  const tokenCount = document.getElementById('token-count');
  const lemmaCount = document.getElementById('lemma-count');

  // Stats
  const statScanned = document.getElementById('stat-scanned');
  const statSpam = document.getElementById('stat-spam');
  const statHam = document.getElementById('stat-ham');
  const statBar = document.getElementById('stat-bar');

  // Pipeline steps
  const pipelineStepIds = ['step-tokenize', 'step-lemma', 'step-embed', 'step-classify'];

  // ── API Configuration ──
  // Change this to your backend URL. Use '' for same-origin (when served by FastAPI)
  const API_BASE = 'http://localhost:8000';

  // Session counters
  let scannedCount = 0;
  let spamCount = 0;
  let hamCount = 0;
  let isAnalyzing = false;

  // ═══════════════ PARTICLE BACKGROUND ═══════════════
  const canvas = document.getElementById('particles-canvas');
  const ctx = canvas.getContext('2d');
  let particles = [];

  function initParticles() {
    canvas.width = window.innerWidth;
    canvas.height = window.innerHeight;
    particles = [];
    const count = Math.floor((canvas.width * canvas.height) / 18000);
    for (let i = 0; i < count; i++) {
      particles.push({
        x: Math.random() * canvas.width,
        y: Math.random() * canvas.height,
        size: Math.random() * 2 + 0.5,
        speedX: (Math.random() - 0.5) * 0.3,
        speedY: (Math.random() - 0.5) * 0.3,
        opacity: Math.random() * 0.5 + 0.1,
      });
    }
  }

  function animateParticles() {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    const isDark = document.documentElement.getAttribute('data-theme') === 'dark';
    const color = isDark ? '96, 165, 250' : '59, 130, 246';

    particles.forEach((p) => {
      p.x += p.speedX;
      p.y += p.speedY;

      if (p.x < 0) p.x = canvas.width;
      if (p.x > canvas.width) p.x = 0;
      if (p.y < 0) p.y = canvas.height;
      if (p.y > canvas.height) p.y = 0;

      ctx.beginPath();
      ctx.arc(p.x, p.y, p.size, 0, Math.PI * 2);
      ctx.fillStyle = `rgba(${color}, ${p.opacity * 0.15})`;
      ctx.fill();
    });

    // Draw connections
    for (let i = 0; i < particles.length; i++) {
      for (let j = i + 1; j < particles.length; j++) {
        const dx = particles[i].x - particles[j].x;
        const dy = particles[i].y - particles[j].y;
        const dist = Math.sqrt(dx * dx + dy * dy);
        if (dist < 100) {
          ctx.beginPath();
          ctx.moveTo(particles[i].x, particles[i].y);
          ctx.lineTo(particles[j].x, particles[j].y);
          ctx.strokeStyle = `rgba(${color}, ${(1 - dist / 100) * 0.06})`;
          ctx.lineWidth = 0.5;
          ctx.stroke();
        }
      }
    }

    requestAnimationFrame(animateParticles);
  }

  initParticles();
  animateParticles();
  window.addEventListener('resize', initParticles);

  // ═══════════════ DARK MODE TOGGLE ═══════════════
  const savedTheme = localStorage.getItem('spamshield-theme') || 'light';
  document.documentElement.setAttribute('data-theme', savedTheme);

  btnTheme.addEventListener('click', () => {
    const current = document.documentElement.getAttribute('data-theme');
    const next = current === 'light' ? 'dark' : 'light';
    document.documentElement.setAttribute('data-theme', next);
    localStorage.setItem('spamshield-theme', next);
    showToast(`Switched to ${next} mode`, 'info');
  });

  // ═══════════════ TOAST NOTIFICATIONS ═══════════════
  const toastContainer = document.getElementById('toast-container');

  function showToast(message, type = 'info', duration = 3000) {
    const icons = {
      success: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M22 11.08V12a10 10 0 11-5.93-9.14"/><path d="M22 4L12 14.01l-3-3"/></svg>',
      error: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="10"/><path d="M15 9l-6 6M9 9l6 6"/></svg>',
      info: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="10"/><path d="M12 16v-4M12 8h.01"/></svg>',
      warning: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M10.29 3.86L1.82 18a2 2 0 001.71 3h16.94a2 2 0 001.71-3L13.71 3.86a2 2 0 00-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>',
    };

    const toast = document.createElement('div');
    toast.className = 'toast';
    toast.innerHTML = `
      <div class="toast-icon ${type}">${icons[type]}</div>
      <span>${message}</span>
    `;
    toastContainer.appendChild(toast);

    setTimeout(() => {
      toast.classList.add('toast-out');
      toast.addEventListener('animationend', () => toast.remove());
    }, duration);
  }

  // ═══════════════ DRAG & DROP ═══════════════
  ['dragenter', 'dragover'].forEach(event => {
    dropZone.addEventListener(event, (e) => {
      e.preventDefault();
      dropOverlay.classList.add('visible');
    });
  });

  ['dragleave', 'drop'].forEach(event => {
    dropZone.addEventListener(event, () => {
      dropOverlay.classList.remove('visible');
    });
  });

  dropZone.addEventListener('drop', async (e) => {
    e.preventDefault();
    const files = e.dataTransfer.files;
    if (files.length > 0) {
      const file = files[0];
      if (file.type.startsWith('text/') || file.name.endsWith('.eml') || file.name.endsWith('.txt')) {
        const text = await file.text();
        emailInput.value = text;
        updateCounts();
        showToast(`Loaded "${file.name}" successfully`, 'success');
      } else {
        showToast('Please drop a text or email file', 'warning');
      }
    }
  });

  // ═══════════════ KEYBOARD SHORTCUTS ═══════════════
  document.addEventListener('keydown', (e) => {
    // Ctrl+Enter to analyze
    if (e.ctrlKey && e.key === 'Enter') {
      e.preventDefault();
      if (!isAnalyzing) btnAnalyze.click();
    }
    // Ctrl+L to load sample
    if (e.ctrlKey && e.key === 'l') {
      e.preventDefault();
      btnSample.click();
    }
    // Escape to clear
    if (e.key === 'Escape') {
      btnClear.click();
    }
  });

  // ═══════════════ RIPPLE EFFECT ═══════════════
  btnAnalyze.addEventListener('mousedown', function(e) {
    const ripple = this.querySelector('.btn-ripple');
    const rect = this.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    ripple.style.left = x + 'px';
    ripple.style.top = y + 'px';
    ripple.style.width = ripple.style.height = Math.max(rect.width, rect.height) + 'px';
    ripple.classList.remove('active');
    void ripple.offsetWidth; // force reflow
    ripple.classList.add('active');
  });

  // ── Sample Emails ──
  const sampleEmails = [
    {
      subject: "URGENT: You've Won $50,000!!! Claim Now!",
      body: `Dear Valued Customer,

CONGRATULATIONS!!! You have been randomly selected as the WINNER of our $50,000.00 INTERNATIONAL LOTTERY PRIZE!

This is NOT a joke! Your email was drawn from over 2,000,000 entries worldwide. To claim your prize money immediately, you MUST reply within 24 hours with the following personal information:

- Full Legal Name
- Bank Account Number
- Social Security Number
- Date of Birth

Send your details to: claims@prize-worldwide-lottery.tk

Act NOW before your prize is forfeited! This offer expires TONIGHT at midnight!

Dr. James Williams
International Prize Commission
Phone: +44-555-0199`
    },
    {
      subject: "Team standup notes - March 15",
      body: `Hi team,

Here are the notes from today's standup meeting:

1. Sarah finished the API integration for the payment module. Tests are passing on staging.

2. Mike is still working on the dashboard redesign. Expected to have the first draft ready by Wednesday.

3. The client meeting is rescheduled to Thursday at 2 PM. Please review the proposal document before then.

4. Reminder: Code freeze for v2.3 release is Friday. Please submit all PRs by end of day Thursday.

Let me know if I missed anything.

Best,
Alex Chen
Engineering Manager`
    },
    {
      subject: "Re: Your Account Has Been Compromised - Action Required",
      body: `SECURITY ALERT!

We detected unauthorized access to your account. Your account will be SUSPENDED unless you verify your identity within 12 hours.

Click the link below to verify your account immediately:
http://secure-bankverify.com/login?user=verify&token=x8dk2

WARNING: Failure to verify will result in permanent suspension of your account and loss of all funds.

If you did not request this verification, please click the link anyway to confirm your identity is safe.

Regards,
Security Team
Customer Protection Department

This is an automated message. Do not reply directly.`
    },
    {
      subject: "Quarterly performance review - Schedule",
      body: `Hi Jennifer,

I'd like to schedule your quarterly performance review for next week. I have the following time slots available:

- Tuesday, March 18: 10:00 AM - 11:00 AM
- Wednesday, March 19: 2:00 PM - 3:00 PM  
- Thursday, March 20: 11:00 AM - 12:00 PM

Please review the self-assessment form I shared via Google Drive and have it completed before our meeting. 

Your contributions to the mobile app launch were outstanding, and I'm looking forward to discussing your goals for Q2.

Let me know which time works best for you.

Best regards,
David Park
VP of Engineering`
    }
  ];
  let sampleIndex = 0;

  // ═══════════════ INPUT HANDLERS ═══════════════
  emailInput.addEventListener('input', updateCounts);

  function updateCounts() {
    const text = emailInput.value;
    charCount.textContent = text.length.toLocaleString();
    const words = text.trim() ? text.trim().split(/\s+/).length : 0;
    wordCount.textContent = words.toLocaleString();
  }

  // Paste
  btnPaste.addEventListener('click', async () => {
    try {
      const text = await navigator.clipboard.readText();
      emailInput.value = text;
      updateCounts();
      emailInput.focus();
      showToast('Pasted from clipboard', 'success');
    } catch {
      showToast('Could not access clipboard', 'warning');
      emailInput.focus();
    }
  });

  // Clear
  btnClear.addEventListener('click', () => {
    if (!emailInput.value && !subjectInput.value) return;
    emailInput.value = '';
    subjectInput.value = '';
    updateCounts();
    resetResults();
    emailInput.focus();
    showToast('Input cleared', 'info');
  });

  // Load Sample
  btnSample.addEventListener('click', () => {
    const sample = sampleEmails[sampleIndex % sampleEmails.length];
    emailInput.value = sample.body;
    subjectInput.value = sample.subject;
    sampleIndex++;
    updateCounts();
    emailInput.focus();
    const label = sampleIndex % 2 === 0 ? 'legitimate' : 'spam';
    showToast(`Loaded sample ${label} email`, 'info');
  });

  // Analyze
  btnAnalyze.addEventListener('click', () => {
    const text = emailInput.value.trim();
    if (!text) {
      emailInput.focus();
      shakeElement(emailInput);
      showToast('Please enter email content first', 'warning');
      return;
    }
    if (isAnalyzing) return;
    runAnalysis(text, subjectInput.value.trim());
  });

  function shakeElement(el) {
    el.style.animation = 'shake 0.4s ease';
    el.addEventListener('animationend', () => {
      el.style.animation = '';
    }, { once: true });
  }

  // Add shake keyframes
  const shakeStyle = document.createElement('style');
  shakeStyle.textContent = `
    @keyframes shake {
      0%, 100% { transform: translateX(0); }
      20% { transform: translateX(-6px); }
      40% { transform: translateX(6px); }
      60% { transform: translateX(-4px); }
      80% { transform: translateX(4px); }
    }
  `;
  document.head.appendChild(shakeStyle);

  // ═══════════════ RESET RESULTS ═══════════════
  function resetResults() {
    gaugeSection.style.display = 'none';
    confidenceSection.style.display = 'none';
    insightsSection.style.display = 'none';
    scanOverlay.classList.remove('visible');
    resultBadge.className = 'result-badge';
    resultBadge.querySelector('span').textContent = 'Awaiting Input';
    verdictArea.innerHTML = `
      <div class="verdict-placeholder">
        <div class="placeholder-animation">
          <div class="placeholder-ring"></div>
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" class="placeholder-icon">
            <path d="M4 4h16c1.1 0 2 .9 2 2v12c0 1.1-.9 2-2 2H4c-1.1 0-2-.9-2-2V6c0-1.1.9-2 2-2z"/>
            <polyline points="22,6 12,13 2,6"/>
          </svg>
        </div>
        <p class="placeholder-text">Enter email content and press<br/><kbd>Ctrl</kbd>+<kbd>Enter</kbd> or click <strong>Analyze</strong></p>
      </div>
    `;
    pipelineStepIds.forEach(id => {
      document.getElementById(id).classList.remove('active', 'done');
    });
  }

  // ═══════════════ CONFETTI ═══════════════
  function launchConfetti() {
    const colors = ['#10B981', '#34D399', '#6EE7B7', '#3B82F6', '#60A5FA', '#8B5CF6'];
    for (let i = 0; i < 40; i++) {
      const piece = document.createElement('div');
      piece.className = 'confetti-piece';
      piece.style.left = (50 + (Math.random() - 0.5) * 40) + '%';
      piece.style.top = '30%';
      piece.style.background = colors[Math.floor(Math.random() * colors.length)];
      piece.style.width = (Math.random() * 8 + 4) + 'px';
      piece.style.height = (Math.random() * 8 + 4) + 'px';
      piece.style.animationDuration = (Math.random() * 1.5 + 1) + 's';
      piece.style.animationDelay = (Math.random() * 0.3) + 's';
      document.body.appendChild(piece);
      setTimeout(() => piece.remove(), 3000);
    }
  }

  // ═══════════════ ANALYSIS ENGINE (API-CONNECTED) ═══════════════
  async function runAnalysis(text, subject) {
    isAnalyzing = true;
    btnAnalyze.classList.add('loading');
    resetResults();

    // Show scanning overlay
    scanOverlay.classList.add('visible');
    scanProgress.style.width = '0%';

    const scanSteps = [
      { label: 'Tokenizing input…', progress: 15 },
      { label: 'Applying lemmatization…', progress: 35 },
      { label: 'Generating BERT embeddings…', progress: 55 },
      { label: 'Running classification…', progress: 80 },
      { label: 'Compiling results…', progress: 100 },
    ];

    // Start pipeline animation
    const pipelinePromise = (async () => {
      for (let i = 0; i < pipelineStepIds.length; i++) {
        scanLabel.textContent = scanSteps[i].label;
        scanProgress.style.width = scanSteps[i].progress + '%';
        if (i > 0) {
          document.getElementById(pipelineStepIds[i - 1]).classList.remove('active');
          document.getElementById(pipelineStepIds[i - 1]).classList.add('done');
        }
        document.getElementById(pipelineStepIds[i]).classList.add('active');
        await delay(400);
      }
    })();

    // Call the backend API in parallel with pipeline animation
    let result = null;
    let apiError = false;

    try {
      const response = await fetch(`${API_BASE}/analyze`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ subject: subject, body: text }),
      });

      if (!response.ok) {
        throw new Error(`API error: ${response.status}`);
      }

      result = await response.json();
    } catch (err) {
      console.warn('API unavailable, using client-side fallback:', err.message);
      apiError = true;
      // Client-side fallback (same as original mock logic)
      result = clientSideFallback(text, subject);
    }

    // Wait for pipeline animation to finish
    await pipelinePromise;

    // Final pipeline step
    scanLabel.textContent = scanSteps[4].label;
    scanProgress.style.width = '100%';
    await delay(300);
    document.getElementById(pipelineStepIds[3]).classList.remove('active');
    document.getElementById(pipelineStepIds[3]).classList.add('done');

    // ── Extract results ──
    const spamScore = Math.round((result.spam_probability * 100) * 10) / 10;
    const hamScore = Math.round((100 - spamScore) * 10) / 10;
    const isSpam = spamScore > 50;
    const tokens = result.tokens || [];
    const lemmas = result.lemmas || [];
    const indicators = result.indicators || [];

    // ── Hide scanning overlay & show results ──
    scanOverlay.classList.remove('visible');
    btnAnalyze.classList.remove('loading');
    isAnalyzing = false;

    // Update stats with bump animation
    scannedCount++;
    if (isSpam) spamCount++;
    else hamCount++;

    updateStat(statScanned, scannedCount);
    updateStat(statSpam, spamCount);
    updateStat(statHam, hamCount);

    const safeRate = scannedCount > 0 ? (hamCount / scannedCount * 100) : 0;
    statBar.style.width = safeRate + '%';

    // Show verdict
    showVerdict(isSpam, spamScore);

    // Show gauge
    gaugeSection.style.display = 'block';
    animateGauge(spamScore);

    // Show confidence
    confidenceSection.style.display = 'block';
    animateConfidence(spamScore, hamScore, indicators);

    // Show insights
    insightsSection.style.display = 'block';
    showTokens(tokens);
    showLemmas(lemmas);

    // Update badge
    if (isSpam) {
      resultBadge.className = 'result-badge spam';
      resultBadge.querySelector('span').textContent = '⚠ Spam Detected';
    } else if (spamScore > 30) {
      resultBadge.className = 'result-badge warning';
      resultBadge.querySelector('span').textContent = '⚡ Caution';
    } else {
      resultBadge.className = 'result-badge safe';
      resultBadge.querySelector('span').textContent = '✓ Safe Email';
    }

    // Toast + Confetti
    const modeLabel = result.is_mock ? ' (Mock)' : '';
    if (apiError) {
      showToast('⚠ API unavailable — using client-side fallback', 'warning');
    }
    if (isSpam) {
      showToast(`⚠ Spam detected with ${spamScore.toFixed(1)}% confidence${modeLabel}`, 'error');
    } else {
      showToast(`✓ Email verified as safe (${hamScore.toFixed(1)}% confidence)${modeLabel}`, 'success');
      if (spamScore < 10) launchConfetti();
    }
  }

  // ═══════════════ CLIENT-SIDE FALLBACK ═══════════════
  // Used when the Python backend is not running
  function clientSideFallback(text, subject) {
    const fullText = (subject + ' ' + text).toLowerCase();
    let score = 0;
    const detectedFeatures = [];

    // Spam keyword matching
    const spamIndicators = {
      high: ['congratulations', 'winner', 'lottery', 'prize', 'claim', 'urgent', 'act now', 'free', 'cash', 'million', 'billion', 'bank account', 'social security', 'ssn', 'password', 'suspended', 'compromised', 'verify your account', 'click here', 'limited time', 'expires tonight', 'forfeited'],
      medium: ['offer', 'discount', 'deal', 'guaranteed', 'opportunity', 'selected', 'exclusive', 'promotion', 'unsubscribe', 'opt-out', 'credit card', 'investment', 'earn money', 'work from home', 'risk free'],
      low: ['dear customer', 'valued customer', 'dear friend', 'dear sir', 'automated message', 'do not reply', 'bulk mail', '.tk', '.xyz']
    };

    spamIndicators.high.forEach(kw => {
      if (fullText.includes(kw)) { score += 12 + Math.random() * 5; detectedFeatures.push({ text: kw, level: 'high' }); }
    });
    spamIndicators.medium.forEach(kw => {
      if (fullText.includes(kw)) { score += 5 + Math.random() * 3; detectedFeatures.push({ text: kw, level: 'medium' }); }
    });
    spamIndicators.low.forEach(kw => {
      if (fullText.includes(kw)) { score += 2 + Math.random() * 2; detectedFeatures.push({ text: kw, level: 'low' }); }
    });

    const capsWords = text.match(/\b[A-Z]{3,}\b/g);
    if (capsWords && capsWords.length > 2) {
      score += capsWords.length * 2;
      detectedFeatures.push({ text: `${capsWords.length} ALL-CAPS words`, level: 'medium' });
    }

    const excessivePunct = text.match(/[!?]{2,}/g);
    if (excessivePunct) {
      score += excessivePunct.length * 3;
      detectedFeatures.push({ text: 'Excessive punctuation', level: 'medium' });
    }

    score = Math.min(100, Math.max(0, score + Math.random() * 6 - 3));
    score = Math.round(score * 10) / 10;

    // Simulated tokens
    const words = text.split(/\s+/).filter(w => w.length > 0);
    const tokens = [];
    words.forEach(word => {
      const clean = word.replace(/[^a-zA-Z0-9']/g, '').toLowerCase();
      if (clean.length > 8 && Math.random() > 0.4) {
        const mid = Math.floor(clean.length / 2);
        tokens.push(clean.substring(0, mid));
        tokens.push('##' + clean.substring(mid));
      } else if (clean) {
        tokens.push(clean);
      }
    });

    // Simulated lemmas
    const lemmaMap = {
      'running': 'run', 'selected': 'select', 'congratulations': 'congratulate',
      'winning': 'win', 'winner': 'win', 'suspended': 'suspend',
      'detected': 'detect', 'verified': 'verify', 'completed': 'complete',
      'automated': 'automate', 'randomly': 'random', 'forfeited': 'forfeit',
      'expires': 'expire', 'contributions': 'contribution', 'entries': 'entry',
    };
    const lemmas = [];
    const uniqueWords = [...new Set(words.map(w => w.replace(/[^a-zA-Z]/g, '').toLowerCase()).filter(w => w.length > 3))];
    uniqueWords.slice(0, 15).forEach(word => {
      const lemma = lemmaMap[word];
      if (lemma && lemma !== word) lemmas.push({ original: word, lemma: lemma });
    });

    return {
      spam_probability: score / 100,
      confidence_scores: { spam: score, ham: Math.round((100 - score) * 10) / 10 },
      tokens: tokens.slice(0, 50),
      lemmas: lemmas.slice(0, 10),
      indicators: detectedFeatures.slice(0, 8),
      is_mock: true,
    };
  }

  function updateStat(el, value) {
    el.textContent = value;
    el.classList.remove('bump');
    void el.offsetWidth;
    el.classList.add('bump');
  }

  // ── Show Verdict ──
  function showVerdict(isSpam, score) {
    const spamIcon = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M10.29 3.86L1.82 18a2 2 0 001.71 3h16.94a2 2 0 001.71-3L13.71 3.86a2 2 0 00-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>`;
    const safeIcon = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><path d="M9 12l2 2 4-4"/></svg>`;

    verdictArea.innerHTML = `
      <div class="verdict-result">
        <div class="verdict-icon-circle ${isSpam ? 'spam' : 'safe'}">
          ${isSpam ? spamIcon : safeIcon}
        </div>
        <span class="verdict-text ${isSpam ? 'spam' : 'safe'}">${isSpam ? 'Spam Detected' : 'Email is Safe'}</span>
        <span class="verdict-subtext">Confidence: ${score.toFixed(1)}% ${isSpam ? 'spam' : 'legitimate'}</span>
      </div>
    `;
  }

  // ── Animate Gauge ──
  function animateGauge(score) {
    const totalArc = 283;
    const offset = totalArc - (score / 100 * totalArc);
    const needleAngle = -90 + (score / 100 * 180);

    gaugeFill.setAttribute('stroke-dashoffset', totalArc);
    gaugeNeedle.setAttribute('transform', 'rotate(-90, 120, 130)');
    gaugeValue.textContent = '—';

    requestAnimationFrame(() => {
      setTimeout(() => {
        gaugeFill.setAttribute('stroke-dashoffset', offset);
        gaugeNeedle.setAttribute('transform', `rotate(${needleAngle}, 120, 130)`);
        animateNumber(gaugeValue, 0, score, 1200, v => v.toFixed(1) + '%');
      }, 100);
    });
  }

  // ── Animate Confidence ──
  function animateConfidence(spamScore, hamScore, features) {
    confSpamBar.style.width = '0%';
    confHamBar.style.width = '0%';
    confSpam.textContent = '0%';
    confHam.textContent = '0%';

    setTimeout(() => {
      confSpamBar.style.width = spamScore + '%';
      confHamBar.style.width = hamScore + '%';
      animateNumber(confSpam, 0, spamScore, 1000, v => v.toFixed(1) + '%');
      animateNumber(confHam, 0, hamScore, 1000, v => v.toFixed(1) + '%');
    }, 200);

    featureChips.innerHTML = '';
    features.slice(0, 8).forEach((f, i) => {
      const chip = document.createElement('span');
      chip.className = `feature-chip ${f.level}`;
      chip.style.animationDelay = `${i * 80}ms`;
      chip.innerHTML = `<span class="chip-dot"></span>${capitalize(f.text)}`;
      featureChips.appendChild(chip);
    });

    if (features.length === 0) {
      featureChips.innerHTML = '<span class="feature-chip low"><span class="chip-dot"></span>No suspicious patterns</span>';
    }
  }

  // ── Show Tokens ──
  function showTokens(tokens) {
    tokenPreview.innerHTML = '';
    tokenCount.textContent = `${tokens.length} tokens`;
    tokens.slice(0, 30).forEach((t, i) => {
      const tag = document.createElement('span');
      tag.className = 'token-tag';
      tag.textContent = t;
      tag.style.animation = `chipIn 0.3s ease ${i * 30}ms both`;
      tokenPreview.appendChild(tag);
    });
    if (tokens.length > 30) {
      const more = document.createElement('span');
      more.className = 'token-tag';
      more.textContent = `+${tokens.length - 30} more`;
      more.style.opacity = '0.6';
      tokenPreview.appendChild(more);
    }
  }

  // ── Show Lemmas ──
  function showLemmas(lemmas) {
    lemmaPreview.innerHTML = '';
    lemmaCount.textContent = `${lemmas.length} lemmas`;
    lemmas.forEach((l, i) => {
      const tag = document.createElement('span');
      tag.className = 'lemma-tag';
      tag.textContent = l.original;
      tag.style.animation = `chipIn 0.3s ease ${i * 60}ms both`;
      lemmaPreview.appendChild(tag);

      const arrow = document.createElement('span');
      arrow.className = 'lemma-arrow';
      arrow.textContent = '→';
      lemmaPreview.appendChild(arrow);

      const ltag = document.createElement('span');
      ltag.className = 'lemma-tag';
      ltag.textContent = l.lemma;
      ltag.style.fontWeight = '600';
      ltag.style.animation = `chipIn 0.3s ease ${i * 60 + 30}ms both`;
      lemmaPreview.appendChild(ltag);
    });

    if (lemmas.length === 0) {
      const tag = document.createElement('span');
      tag.className = 'lemma-tag';
      tag.style.opacity = '0.5';
      tag.textContent = 'No transformations detected';
      lemmaPreview.appendChild(tag);
    }
  }

  // ── Utility ──
  function animateNumber(el, from, to, duration, formatter) {
    const start = performance.now();
    function step(now) {
      const elapsed = now - start;
      const progress = Math.min(elapsed / duration, 1);
      const eased = 1 - Math.pow(1 - progress, 3);
      const current = from + (to - from) * eased;
      el.textContent = formatter(current);
      if (progress < 1) requestAnimationFrame(step);
    }
    requestAnimationFrame(step);
  }

  function delay(ms) {
    return new Promise(resolve => setTimeout(resolve, ms));
  }

  function capitalize(str) {
    return str.charAt(0).toUpperCase() + str.slice(1);
  }

  // ── Nav Items ──
  document.querySelectorAll('.nav-item').forEach(item => {
    item.addEventListener('click', (e) => {
      e.preventDefault();
      document.querySelectorAll('.nav-item').forEach(n => n.classList.remove('active'));
      item.classList.add('active');
    });
  });
});
