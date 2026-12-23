// nav.js — Barra superior: sombra al desplazar, menú móvil y sección activa.
(function () {
  'use strict';

  const bar = document.getElementById('navbar');
  const toggle = document.getElementById('navToggle');
  const links = document.getElementById('navLinks');

  if (!bar) return;
  addEventListener('scroll', () => bar.classList.toggle('scrolled', scrollY > 10), { passive: true });
  // las crónicas solo tienen un enlace de vuelta: sin menú desplegable
  if (!toggle || !links) return;

  // menú móvil
  const setOpen = (open) => {
    links.classList.toggle('open', open);
    toggle.setAttribute('aria-expanded', String(open));
    toggle.innerHTML = open ? '&times;' : '&#9776;';
  };
  toggle.addEventListener('click', () => setOpen(!links.classList.contains('open')));
  links.addEventListener('click', (e) => { if (e.target.tagName === 'A') setOpen(false); });
  document.addEventListener('pointerdown', (e) => {
    if (links.classList.contains('open') && !bar.contains(e.target)) setOpen(false);
  }, { passive: true });
  addEventListener('keydown', (e) => { if (e.key === 'Escape') setOpen(false); });

  // resalta el enlace de la sección visible
  const anchors = [...links.querySelectorAll('a[href^="#"]')];
  const targets = anchors.map((a) => document.querySelector(a.getAttribute('href'))).filter(Boolean);
  if ('IntersectionObserver' in window && targets.length) {
    const obs = new IntersectionObserver((entries) => {
      for (const en of entries) {
        if (!en.isIntersecting) continue;
        for (const a of anchors) a.classList.toggle('on', a.getAttribute('href') === '#' + en.target.id);
      }
    }, { rootMargin: '-45% 0px -50% 0px' });
    targets.forEach((t) => obs.observe(t));
  }
})();
