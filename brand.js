/* language switch shared by the page: T(ar, en) picks the text, onLang(fn) redraws dynamic parts */
var langHooks = [];
function isEn(){ return document.documentElement.lang === 'en'; }
function T(ar, en){ return isEn() ? en : ar; }
function N(value, digits){ return Number(value).toLocaleString(isEn() ? 'en-US' : 'ar-EG', {minimumFractionDigits: digits || 0, maximumFractionDigits: digits || 0}); }
function onLang(fn){ langHooks.push(fn); fn(); }
function $(id){ return document.getElementById(id); }
function setLang(lang){
  var html = document.documentElement, b = $('lang');
  html.lang = lang; html.dir = lang === 'en' ? 'ltr' : 'rtl';
  b.textContent = lang === 'en' ? 'ع' : 'EN';
  b.setAttribute('aria-label', lang === 'en' ? 'التبديل إلى العربية' : 'Switch to English');
  document.title = document.body.dataset[lang === 'en' ? 'titleEn' : 'titleAr'];
  document.querySelectorAll('[data-ph-ar]').forEach(function(el){ el.placeholder = lang === 'en' ? el.dataset.phEn : el.dataset.phAr; });
  document.querySelectorAll('option[data-ar]').forEach(function(el){ el.textContent = lang === 'en' ? el.dataset.en : el.dataset.ar; });
  langHooks.forEach(function(fn){ fn(); });
  try { localStorage.setItem('lang', lang); } catch (e) { /* storage is blocked: the choice lasts for this visit */ }
}
$('lang').addEventListener('click', function(){ setLang(isEn() ? 'ar' : 'en'); });
function startLang(){ var saved = null; try { saved = localStorage.getItem('lang'); } catch (e) { /* use Arabic */ } setLang(saved === 'en' ? 'en' : 'ar'); }
