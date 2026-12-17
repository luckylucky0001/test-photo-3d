// Sample product for the visuals: a two-seat sofa built from rounded boxes (three.js r147, z up, metres).
// Local frame: x = depth (0 = back, W = front), y = length (0..L), z = up. Shared by index.html and composite.html.
(function () {
  const COLORWAYS = {
    green: { en: "Forest green velvet", zh: "森林绿丝绒", fabric: "#34573f", sheen: 0.45, rough: 0.86, pillows: ["#c08a2e", "#e6dcc6"] },
    caramel: { en: "Caramel leather", zh: "焦糖色皮革", fabric: "#94623c", sheen: 0.0, rough: 0.48, pillows: ["#e6dcc6", "#34302d"] },
    oat: { en: "Oat bouclé", zh: "燕麦色圈绒", fabric: "#cdc2ab", sheen: 0.25, rough: 0.97, pillows: ["#a5502f", "#7f8d72"] },
    calib: { en: "white (exposure calibration)", zh: "白色（曝光校准）", fabric: "#efece4", sheen: 0, rough: 0.92, pillows: ["#efece4", "#efece4"] },
  };

  function fabricTexture(THREE, kind) {
    const c = document.createElement("canvas"); c.width = c.height = 256;
    const g = c.getContext("2d"), img = g.createImageData(256, 256);
    let s = kind === "oat" ? 7 : 3;
    for (let i = 0; i < 256 * 256; i++) {
      const x = i % 256, y = (i / 256) | 0;
      s = (s * 16807) % 2147483647;
      const n = (s / 2147483647) * (kind === "oat" ? 90 : 36);
      const weave = kind === "caramel" ? 0 : ((x % 4 < 2) !== (y % 4 < 2) ? 14 : 0);
      const v = 120 + n + weave;
      img.data.set([v, v, v, 255], i * 4);
    }
    g.putImageData(img, 0, 0);
    const t = new THREE.CanvasTexture(c);
    t.wrapS = t.wrapT = THREE.RepeatWrapping; t.repeat.set(kind === "oat" ? 6 : 10, kind === "oat" ? 6 : 10);
    return t;
  }

  function colorTexture(THREE, hex, kind) {
    const c = document.createElement("canvas"); c.width = c.height = 128;
    const g = c.getContext("2d"), img = g.createImageData(128, 128), base = new THREE.Color(hex);
    let s = 11;
    for (let i = 0; i < 128 * 128; i++) {
      s = (s * 16807) % 2147483647;
      const k = 1 + ((s / 2147483647) - 0.5) * (kind === "oat" ? 0.16 : kind === "caramel" ? 0.05 : 0.08);
      img.data.set([base.r * 255 * k, base.g * 255 * k, base.b * 255 * k, 255].map((v) => Math.max(0, Math.min(255, v))), i * 4);
    }
    g.putImageData(img, 0, 0);
    const t = new THREE.CanvasTexture(c);
    t.encoding = THREE.sRGBEncoding; t.wrapS = t.wrapT = THREE.RepeatWrapping; t.repeat.set(3, 3);
    return t;
  }

  function pillowGeometry(THREE, s, t) {
    // a stuffed square: full thickness in the middle, pinched to a seam at the edges, corners pulled in a little
    const geo = new THREE.BoxGeometry(t, s, s, 1, 28, 28), p = geo.attributes.position;
    for (let i = 0; i < p.count; i++) {
      const y = p.getY(i) / (s / 2), z = p.getZ(i) / (s / 2);
      const f = Math.pow(Math.max(0, 1 - Math.abs(y) ** 3), 0.55) * Math.pow(Math.max(0, 1 - Math.abs(z) ** 3), 0.55);
      const pinch = 1 - 0.07 * (1 - f);
      p.setXYZ(i, Math.sign(p.getX(i)) * (t / 2) * Math.max(f, 0.04), p.getY(i) * pinch, p.getZ(i) * pinch);
    }
    geo.computeVertexNormals();
    return geo;
  }

  function puff(geo, amount, axis) {
    // push the faces of a cushion outward along `axis` (index 0..2), most in the middle: a plump cushion
    const p = geo.attributes.position;
    geo.computeBoundingBox();
    const bb = geo.boundingBox, half = [0, 1, 2].map((k) => (bb.max.getComponent(k) - bb.min.getComponent(k)) / 2);
    const o = [0, 1, 2].filter((k) => k !== axis);
    for (let i = 0; i < p.count; i++) {
      const v = [p.getX(i), p.getY(i), p.getZ(i)];
      const f = Math.max(0, 1 - (v[o[0]] / half[o[0]]) ** 2) * Math.max(0, 1 - (v[o[1]] / half[o[1]]) ** 2);
      v[axis] += Math.sign(v[axis]) * amount * f;
      p.setXYZ(i, v[0], v[1], v[2]);
    }
    geo.computeVertexNormals();
    return geo;
  }

  function buildSofa(THREE, dims, colorway) {
    const { L, W, H } = dims, cw = COLORWAYS[colorway] || COLORWAYS.green;
    const RB = THREE.RoundedBoxGeometry;
    const tex = fabricTexture(THREE, colorway);
    const fabric = new THREE.MeshPhysicalMaterial({
      color: "#ffffff", map: colorTexture(THREE, cw.fabric, colorway), roughness: cw.rough, bumpMap: tex, bumpScale: colorway === "caramel" ? 0.0004 : 0.0012,
      sheen: cw.sheen, sheenRoughness: 0.45, sheenColor: new THREE.Color(cw.fabric).lerp(new THREE.Color("#ffffff"), 0.18),
      clearcoat: colorway === "caramel" ? 0.25 : 0, clearcoatRoughness: 0.6,
    });
    const plinthMat = new THREE.MeshStandardMaterial({ color: "#2a2521", roughness: 0.55 });
    const g = new THREE.Group(); g.name = "sofa";
    const add = (geo, mat, x, y, z, rot) => {
      const m = new THREE.Mesh(geo, mat); m.position.set(x, y, z);
      if (rot) m.rotation.set(rot[0], rot[1], rot[2]);
      m.castShadow = m.receiveShadow = true; g.add(m); return m;
    };
    const arm = 0.25, plinth = 0.05, deckTop = 0.30, seatTop = 0.47, armTop = H - 0.06, backTop = H - 0.02;
    const inner = L - 2 * arm;
    add(new RB(W - 0.06, L - 0.06, plinth, 2, 0.01), plinthMat, W / 2, L / 2, plinth / 2);
    for (const y of [arm / 2, L - arm / 2])
      add(new RB(W, arm, armTop - plinth, 5, 0.05), fabric, W / 2, y, plinth + (armTop - plinth) / 2);
    add(new RB(W, inner + 0.02, deckTop - plinth, 3, 0.03), fabric, W / 2, L / 2, plinth + (deckTop - plinth) / 2);
    add(new RB(0.23, inner + 0.02, backTop - deckTop, 4, 0.05), fabric, 0.115, L / 2, deckTop + (backTop - deckTop) / 2);
    const n = 2, cl = inner / n - 0.006;
    for (let i = 0; i < n; i++) {
      const y = arm + (i + 0.5) * (inner / n);
      add(puff(new RB(W - 0.22, cl, seatTop - deckTop, 6, 0.06), 0.014, 2), fabric, 0.22 + (W - 0.22) / 2, y, deckTop + (seatTop - deckTop) / 2);
      add(puff(new RB(0.19, cl, 0.36, 6, 0.07), 0.018, 0), fabric, 0.33, y, seatTop + 0.17, [0, -0.15, 0]);
    }
    cw.pillows.forEach((c, i) => {
      const m = new THREE.MeshPhysicalMaterial({ color: c, roughness: 0.9, bumpMap: tex, bumpScale: 0.001, sheen: 0.4, sheenRoughness: 0.5 });
      const y = i === 0 ? arm + 0.24 : L - arm - 0.24;
      add(pillowGeometry(THREE, 0.4, 0.17), m, 0.44, y, seatTop + 0.17, [i === 0 ? 0.16 : -0.1, -0.36, i === 0 ? 0.12 : -0.08]);
    });
    return g;
  }

  function contactShadow(THREE, w, l, strength) {
    // soft dark rectangle on the floor under the sofa (ambient occlusion stand-in)
    const c = document.createElement("canvas"); c.width = 256; c.height = 256;
    const g = c.getContext("2d");
    for (let i = 0; i < 40; i++) {  // stacked translucent rounded rects = a soft edge without ctx.filter (Safari)
      const m = 6 + i * 1.5;
      g.fillStyle = "rgba(0,0,0,0.045)"; g.beginPath();
      g.roundRect ? g.roundRect(m, m, 256 - 2 * m, 256 - 2 * m, 40) : g.rect(m, m, 256 - 2 * m, 256 - 2 * m);
      g.fill();
    }
    const t = new THREE.CanvasTexture(c);
    const m = new THREE.Mesh(new THREE.PlaneGeometry(w * 1.25, l * 1.12),
      new THREE.MeshBasicMaterial({ map: t, transparent: true, opacity: strength, depthWrite: false, color: "#000", toneMapped: false }));
    m.renderOrder = 1;
    return m;
  }

  window.Furniture = { COLORWAYS, buildSofa, contactShadow };
})();
