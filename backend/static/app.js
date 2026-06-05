const API_BASE = '';

const els = {
  form: document.getElementById('analyzeForm'),
  parameterInput: document.getElementById('parameterInput'),
  baselineFile: document.getElementById('baselineFile'),
  alteredFile: document.getElementById('alteredFile'),
  runBtn: document.getElementById('runBtn'),
  exportBtn: document.getElementById('exportBtn'),
  status: document.getElementById('status'),

  results: document.getElementById('results'),
  regionsCount: document.getElementById('regionsCount'),
  visual: document.getElementById('visual'),
  relevant: document.getElementById('relevant'),
  impactLevel: document.getElementById('impactLevel'),
  reason: document.getElementById('reason'),
  matches: document.getElementById('matches'),

  showDebug: document.getElementById('showDebug'),
  debugBlock: document.getElementById('debugBlock'),
  specJson: document.getElementById('specJson'),
  ocrText: document.getElementById('ocrText'),
  rawJson: document.getElementById('rawJson'),
};

let lastResult = null;

function setStatus(msg, kind = '') {
  els.status.textContent = msg || '';
  els.status.className = 'status' + (kind ? ` ${kind}` : '');
}

function clear(node) {
  if (node) node.innerHTML = '';
}

function downloadJson(filename, data) {
  const blob = new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

function renderResult(data) {
  lastResult = data;
  els.exportBtn.disabled = false;
  els.results.classList.remove('hidden');

  const regions = data?.comparison?.diff_regions || [];
  els.regionsCount.textContent = String(regions.length);

  // Visual
  clear(els.visual);
  if (!regions.length) {
    els.visual.innerHTML = `<div class="reasoning">No meaningful diff regions detected.</div>`;
  } else {
    regions.forEach((r, i) => {
      const b0 = r.baseline_crop ? `data:image/png;base64,${r.baseline_crop}` : '';
      const b1 = r.altered_crop ? `data:image/png;base64,${r.altered_crop}` : '';
      const icons = (r.visual_signals_detected || []).map(String).filter(Boolean);
      const source = r.analysis_source || 'ocr';
      const ocrConf = (typeof r.ocr_confidence === 'number') ? r.ocr_confidence.toFixed(2) : 'n/a';
      const escalated = !!r.vision_escalated;
      const vision = r.vision_result || null;
      const row = document.createElement('div');
      row.className = 'diffGrid';
      row.style.marginTop = i === 0 ? '10px' : '14px';
      row.innerHTML = `
        <div>
          <div class="label" style="margin-top: 0;">Baseline</div>
          ${b0 ? `<img class="screenshot" src="${b0}" alt="Baseline crop ${i + 1}" />` : '<div class="reasoning">No crop</div>'}
        </div>
        <div>
          <div class="label" style="margin-top: 0;">Altered</div>
          ${b1 ? `<img class="screenshot" src="${b1}" alt="Altered crop ${i + 1}" />` : '<div class="reasoning">No crop</div>'}
        </div>
      `;

      const meta = document.createElement('div');
      meta.className = 'reasoning';
      meta.style.gridColumn = '1 / -1';
      meta.style.marginTop = '8px';
      meta.textContent = `Analysis source: ${source} | OCR conf (baseline): ${ocrConf}` + (escalated ? ' | Vision fallback used (low OCR reliability).' : '');
      row.appendChild(meta);

      if (icons.length) {
        const info = document.createElement('div');
        info.className = 'reasoning';
        info.style.gridColumn = '1 / -1';
        info.style.marginTop = '8px';
        info.textContent = `Detected visual icons: ${icons.join(', ')}`;
        row.appendChild(info);
      }

      if (escalated && vision && typeof vision === 'object') {
        const det = Array.isArray(vision.detected_visual_elements) ? vision.detected_visual_elements : [];
        const cats = Array.isArray(vision.semantic_category) ? vision.semantic_category : [];
        const vconf = (typeof vision.confidence === 'number') ? vision.confidence.toFixed(2) : 'n/a';
        const vinfo = document.createElement('div');
        vinfo.className = 'reasoning';
        vinfo.style.gridColumn = '1 / -1';
        vinfo.style.marginTop = '8px';
        vinfo.textContent = `Vision detected: ${det.join(', ') || '—'} | Categories: ${cats.join(', ') || '—'} | Conf: ${vconf}`;
        row.appendChild(vinfo);
      }
      els.visual.appendChild(row);
    });
  }

  // Evaluation
  const evaluation = data?.evaluation || {};
  els.relevant.textContent = evaluation.relevant ? 'Yes' : 'No';
  const impacts = (evaluation.matches || []).map((m) => (m.impact || '').toLowerCase());
  const level = impacts.includes('high') ? 'high' : impacts.includes('medium') ? 'medium' : 'low';
  const levelColor = level === 'high' ? '#b91c1c' : level === 'medium' ? '#b45309' : '#475569';
  els.impactLevel.innerHTML = `<strong style="color:${levelColor}">${level}</strong>`;
  els.reason.textContent = evaluation.reason || '';

  clear(els.matches);
  if (!evaluation.matches || evaluation.matches.length === 0) {
    els.matches.innerHTML = `<div class="reasoning">No matching UX signals found.</div>`;
  } else {
    const ul = document.createElement('ul');
    ul.className = 'list';
    evaluation.matches.forEach((m) => {
      const li = document.createElement('li');
      li.textContent = `${m.signal} (${m.impact}) — ${m.evidence}`;
      ul.appendChild(li);
    });
    els.matches.appendChild(ul);
  }

  // Debug
  const show = !!els.showDebug?.checked;
  els.debugBlock.classList.toggle('hidden', !show);
  if (show) {
    els.specJson.textContent = JSON.stringify(data.spec || {}, null, 2);
    els.ocrText.textContent = data.ocr_text || '';
    els.rawJson.textContent = JSON.stringify(data, null, 2);
  }
}

els.showDebug?.addEventListener('change', () => {
  const show = !!els.showDebug?.checked;
  els.debugBlock.classList.toggle('hidden', !show);
  if (show && lastResult) {
    els.specJson.textContent = JSON.stringify(lastResult.spec || {}, null, 2);
    els.ocrText.textContent = lastResult.ocr_text || '';
    els.rawJson.textContent = JSON.stringify(lastResult, null, 2);
  }
});

els.exportBtn?.addEventListener('click', () => {
  if (!lastResult) return;
  downloadJson('ui_change_analysis.json', lastResult);
});

els.form?.addEventListener('submit', async (e) => {
  e.preventDefault();
  setStatus('');
  els.runBtn.disabled = true;
  els.exportBtn.disabled = true;
  els.results.classList.add('hidden');
  lastResult = null;

  try {
    const parameterText = (els.parameterInput.value || '').trim();
    const baseline = (els.baselineFile.files || [])[0];
    const altered = (els.alteredFile.files || [])[0];

    if (!parameterText) {
      setStatus('Paste parameter definition first.', 'warn');
      return;
    }
    if (!baseline || !altered) {
      setStatus('Upload both baseline and altered screenshots.', 'warn');
      return;
    }

    setStatus('Running analysis…');

    const formData = new FormData();
    formData.append('parameter_input', parameterText);
    formData.append('baseline_file', baseline);
    formData.append('altered_file', altered);

    const resp = await fetch(`${API_BASE}/analyze-ui-change`, { method: 'POST', body: formData });
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      setStatus(data?.detail || data?.message || 'Analysis failed', 'error');
      return;
    }

    renderResult(data);
    setStatus('Analysis complete.', 'ok');
  } catch (err) {
    setStatus('Could not connect to backend. Ensure it is running.', 'error');
  } finally {
    els.runBtn.disabled = false;
  }
});
