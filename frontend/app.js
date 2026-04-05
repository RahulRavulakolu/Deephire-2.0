/**
 * DeepHire 2.0 — Main App JavaScript
 * Landing page animations, counter effects, navigation
 */

// ─── Constants ───────────────────────────────────────────────────────────────
const API_BASE = window.location.hostname === 'localhost' || window.location.hostname === '127.0.0.1'
    ? 'http://localhost:8000'
    : '/api';

// ─── Utility ─────────────────────────────────────────────────────────────────
function $(selector, root = document) { return root.querySelector(selector); }
function $$(selector, root = document) { return [...root.querySelectorAll(selector)]; }

function showToast(message, type = 'success') {
    const existing = document.querySelector('.toast');
    if (existing) existing.remove();

    const icon = type === 'success' ? '✅' : '❌';
    const toast = document.createElement('div');
    toast.className = `toast ${type}`;
    toast.innerHTML = `<span>${icon}</span><span>${message}</span>`;
    document.body.appendChild(toast);
    setTimeout(() => {
        toast.style.animation = 'toastIn 0.3s ease reverse';
        setTimeout(() => toast.remove(), 300);
    }, 4000);
}

// ─── Navigation ───────────────────────────────────────────────────────────────
const navbar = document.getElementById('navbar');
const navToggle = document.getElementById('navToggle');

window.addEventListener('scroll', () => {
    if (window.scrollY > 60) {
        navbar?.classList.add('scrolled');
    } else {
        navbar?.classList.remove('scrolled');
    }
}, { passive: true });

navToggle?.addEventListener('click', () => {
    const links = document.querySelector('.nav-links');
    const actions = document.querySelector('.nav-actions');
    [links, actions].forEach(el => {
        if (el) {
            el.style.display = el.style.display === 'flex' ? 'none' : 'flex';
            el.style.flexDirection = 'column';
        }
    });
});

// ─── Animated Counter ─────────────────────────────────────────────────────────
function animateCount(el, target, duration = 1500) {
    let start = 0;
    const startTime = performance.now();
    const decimals = target % 1 !== 0 ? 1 : 0;

    function step(currentTime) {
        const elapsed = currentTime - startTime;
        const progress = Math.min(elapsed / duration, 1);
        const eased = 1 - Math.pow(1 - progress, 3); // ease-out cubic
        const current = start + (target - start) * eased;
        el.textContent = current < 1 && decimals ? current.toFixed(1) : Math.floor(current);

        if (progress < 1) requestAnimationFrame(step);
        else el.textContent = decimals ? target.toFixed(1) : target;
    }

    requestAnimationFrame(step);
}

// ─── Intersection Observer ────────────────────────────────────────────────────
const io = new IntersectionObserver((entries) => {
    entries.forEach(entry => {
        if (entry.isIntersecting) {
            const el = entry.target;

            // Animate stat counters
            if (el.classList.contains('stat-number')) {
                const target = parseFloat(el.dataset.count || '0');
                animateCount(el, target);
                io.unobserve(el);
            }

            // Animate float card counts
            if (el.classList.contains('animate-count')) {
                const target = parseFloat(el.dataset.target || '0');
                animateCount(el, target);
                io.unobserve(el);
            }

            // Fade in elements
            if (el.dataset.fadeIn) {
                el.classList.add('fade-in-up');
                io.unobserve(el);
            }
        }
    });
}, { threshold: 0.3, rootMargin: '-50px' });

// Observe all stat numbers
$$('.stat-number, .animate-count').forEach(el => io.observe(el));

// ─── Hero Preview Timer ────────────────────────────────────────────────────────
const previewTimerEl = document.getElementById('previewTimer');
if (previewTimerEl) {
    let seconds = 8 * 60 + 32;
    setInterval(() => {
        if (seconds > 0) {
            seconds--;
            const m = Math.floor(seconds / 60).toString().padStart(2, '0');
            const s = (seconds % 60).toString().padStart(2, '0');
            previewTimerEl.textContent = `${m}:${s}`;
        }
    }, 1000);
}

// ─── Typewriter Transcript ────────────────────────────────────────────────────
const transcriptEl = document.getElementById('transcriptText');
const transcriptPhrases = [
    '"...when I designed the microservices architecture, I focused on loose coupling using event-driven patterns with Kafka for async communication between services..."',
    '"...the time complexity is O(n log n) because we\'re using a divide-and-conquer approach with merge sort at each level of recursion..."',
    '"...I implemented circuit breakers in our API gateway to handle downstream service failures gracefully and prevent cascade failures in production..."',
    '"...for the database design, I used PostgreSQL with proper indexing on foreign keys and composite indexes for the most common query patterns..."',
];

let phraseIdx = 0;
if (transcriptEl) {
    setInterval(() => {
        phraseIdx = (phraseIdx + 1) % transcriptPhrases.length;
        transcriptEl.style.opacity = '0';
        setTimeout(() => {
            transcriptEl.textContent = transcriptPhrases[phraseIdx];
            transcriptEl.style.opacity = '1';
        }, 400);
    }, 5000);
}

// ─── Dashboard Score Animation ────────────────────────────────────────────────
const scoreBars = $$('.score-bar[data-value]');
function animateScoreBars() {
    scoreBars.forEach((bar, i) => {
        const val = parseFloat(bar.dataset.value || '0');
        setTimeout(() => {
            bar.style.width = `${val}%`;
        }, i * 150 + 500);
    });
}

const previewWindow = document.querySelector('.preview-window');
if (previewWindow) {
    const previewIO = new IntersectionObserver(([entry]) => {
        if (entry.isIntersecting) {
            animateScoreBars();
            previewIO.disconnect();
        }
    }, { threshold: 0.5 });
    previewIO.observe(previewWindow);
}

// ─── Smooth scroll for anchors ────────────────────────────────────────────────
$$('a[href^="#"]').forEach(a => {
    a.addEventListener('click', e => {
        const target = document.querySelector(a.getAttribute('href'));
        if (target) {
            e.preventDefault();
            target.scrollIntoView({ behavior: 'smooth', block: 'start' });
        }
    });
});

// ─── Feature cards parallax ───────────────────────────────────────────────────
$$('.feature-card').forEach(card => {
    card.addEventListener('mousemove', e => {
        const rect = card.getBoundingClientRect();
        const x = (e.clientX - rect.left) / rect.width - 0.5;
        const y = (e.clientY - rect.top) / rect.height - 0.5;
        card.style.transform = `translateY(-4px) rotateY(${x * 5}deg) rotateX(${-y * 5}deg)`;
    });

    card.addEventListener('mouseleave', () => {
        card.style.transform = '';
    });
});

// ─── Token helpers (used across pages) ────────────────────────────────────────
const Auth = {
    getToken() { return localStorage.getItem('deephire_token'); },
    setToken(token) { localStorage.setItem('deephire_token', token); },
    getUser() {
        try { return JSON.parse(localStorage.getItem('deephire_user') || 'null'); }
        catch { return null; }
    },
    setUser(user) { localStorage.setItem('deephire_user', JSON.stringify(user)); },
    isLoggedIn() { return !!this.getToken(); },
    logout() {
        localStorage.removeItem('deephire_token');
        localStorage.removeItem('deephire_user');
        localStorage.removeItem('deephire_session');
        window.location.href = '/';
    },
    getHeaders() {
        return {
            'Content-Type': 'application/json',
            'Authorization': `Bearer ${this.getToken()}`,
        };
    }
};

// Export globally
window.Auth = Auth;
window.API_BASE = API_BASE;
window.showToast = showToast;

// ─── Update nav based on auth state ──────────────────────────────────────────
if (Auth.isLoggedIn()) {
    const user = Auth.getUser();
    const navActions = document.querySelector('.nav-actions');
    if (navActions && user) {
        navActions.innerHTML = `
      <span style="font-size: 0.875rem; color: var(--text-secondary)">
        ${user.name || user.email}
      </span>
      <a href="/interview.html" class="btn-nav-cta">Start Interview <span>→</span></a>
      <button onclick="Auth.logout()" class="btn-nav-login">Sign Out</button>
    `;
    }
}
