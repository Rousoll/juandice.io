/* Finds the white of the eye and compares its colour with labelled example photos.
   The comparison is learned from very few web images, so it describes likeness and never a diagnosis. */
function median(a){ a.sort(function(x, y){ return x - y; }); return a.length ? a[a.length >> 1] : 0; }
function summary(px){ if (px.length < 25) return null; var L = px.map(function(p){ return p.L; }).sort(function(x, y){ return x - y; }), cut = L[Math.floor(L.length * .4)], top = px.filter(function(p){ return p.L >= cut; }); return {rgb: [0, 1, 2].map(function(k){ return median(top.map(function(p){ return p.rgb[k]; })); }), n: px.length}; }
function pixel(img, x, y){ var i = (y * img.width + x) * 4, c = [lin(img.data[i]), lin(img.data[i + 1]), lin(img.data[i + 2])], l = lab(c); return {rgb: c, L: l.L, a: l.a, b: l.b, x: x, y: y}; }
/* close-up photo of one eye: bright, low-red pixels in the middle of the frame */
function closeUp(img){ var px = [], sx = Math.max(1, Math.round(img.width / 160)), sy = Math.max(1, Math.round(img.height / 110)); for (var y = Math.round(img.height * .18); y < img.height * .82; y += sy) for (var x = Math.round(img.width * .12); x < img.width * .88; x += sx) px.push(pixel(img, x, y)); var L = px.map(function(p){ return p.L; }).sort(function(a, b){ return a - b; }), t = L[Math.floor(L.length * .6)]; return summary(px.filter(function(p){ return p.L > t && Math.abs(p.a) < 14; })); }
/* face photo: inside the eyelid outline, outside the iris. outline and iris are arrays of {x, y} in pixels */
function insideEye(img, outline, iris){
  var xs = outline.map(function(p){ return p.x; }), ys = outline.map(function(p){ return p.y; }), c = iris[0], r = 0, px = []; iris.slice(1).forEach(function(p){ r = Math.max(r, Math.hypot(p.x - c.x, p.y - c.y)); });
  var mid = {x: xs.reduce(function(a, b){ return a + b; }) / xs.length, y: ys.reduce(function(a, b){ return a + b; }) / ys.length}, poly = outline.map(function(p){ return {x: mid.x + (p.x - mid.x) * .86, y: mid.y + (p.y - mid.y) * .74}; });
  function inside(x, y){ var q = false; for (var i = 0, j = poly.length - 1; i < poly.length; j = i++) if ((poly[i].y > y) !== (poly[j].y > y) && x < (poly[j].x - poly[i].x) * (y - poly[i].y) / (poly[j].y - poly[i].y) + poly[i].x) q = !q; return q; }
  for (var y = Math.floor(Math.min.apply(0, ys)); y <= Math.max.apply(0, ys); y++) for (var x = Math.floor(Math.min.apply(0, xs)); x <= Math.max.apply(0, xs); x++) if (x >= 0 && y >= 0 && x < img.width && y < img.height && inside(x, y) && Math.hypot(x - c.x, y - c.y) > r * 1.12) { var p = pixel(img, x, y); if (p.L > 25 && Math.abs(p.a) < 20) px.push(p); }
  var s = summary(px); if (s) { var bestP = null, bestD = 9; px.forEach(function(p){ var d = Math.abs(p.rgb[0] - s.rgb[0]) + Math.abs(p.rgb[2] - s.rgb[2]); if (d < bestD) { bestD = d; bestP = p; } }); s.at = {x: bestP.x, y: bestP.y}; } return s;
}
function features(rgb){ var l = lab(rgb); return [l.b / 20, l.a / 10, l.b / Math.max(l.L, 20)]; }
function likeness(rgb, m){ var f = features(rgb), z = m.w[0]; f.forEach(function(v, i){ z += m.w[i + 1] * (v - m.mean[i]) / m.sd[i]; }); return 1 / (1 + Math.exp(-z)); }
if (typeof module !== 'undefined') module.exports = {closeUp: closeUp, features: features, likeness: likeness, insideEye: insideEye};
