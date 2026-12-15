const state = { examples: [], selected: null, ready: false };
const $ = (id) => document.getElementById(id);
const select = $('sample-select');
const amount = $('amount-input');
const predictButton = $('predict-button');
const errorBanner = $('error-banner');

function setStatus(message, kind = '') {
  $('api-status').textContent = message;
  $('status-light').className = `status-light ${kind}`;
}

function showError(message) {
  errorBanner.textContent = message;
  errorBanner.hidden = false;
}

function clearError() {
  errorBanner.hidden = true;
  errorBanner.textContent = '';
}

function renderFeatures(features) {
  $('feature-grid').replaceChildren(...Array.from({ length: 28 }, (_, index) => {
    const name = `V${index + 1}`;
    const cell = document.createElement('div');
    const label = document.createElement('small');
    const value = document.createElement('strong');
    label.textContent = name;
    value.textContent = Number(features[name]).toFixed(3);
    cell.append(label, value);
    return cell;
  }));
}

function chooseExample() {
  state.selected = state.examples.find((example) => example.id === select.value);
  if (!state.selected) return;
  amount.value = state.selected.features.Amount.toFixed(2);
  renderFeatures(state.selected.features);
  clearError();
  $('result-body').className = 'result-body';
  $('result-body').innerHTML = '<div class="result-orbit"><span>✦</span></div><h3>Ready when you are.</h3><p>Run the model to see the estimated probability and review flag.</p>';
  $('threshold-value').textContent = '—';
}

async function loadExamples() {
  try {
    const response = await fetch('/examples.json');
    if (!response.ok) throw new Error(`Examples unavailable (${response.status})`);
    const data = await response.json();
    state.examples = data.examples;
    select.replaceChildren(...state.examples.map((example) => {
      const option = document.createElement('option');
      option.value = example.id;
      option.textContent = example.title;
      return option;
    }));
    chooseExample();
    predictButton.disabled = false;
  } catch (error) {
    select.replaceChildren();
    showError(`Could not load demo examples: ${error.message}`);
  }
}

async function checkApi() {
  setStatus('Checking model service…');
  try {
    const response = await fetch('/api/ready', { cache: 'no-store' });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const status = await response.json();
    state.ready = true;
    setStatus(`Model service ready · version ${status.model_version}`, 'ready');
  } catch {
    state.ready = false;
    setStatus('Model service is waking up; you can try again shortly.', 'error');
  }
}

function renderResult(result, knownLabel) {
  const probability = Number(result.fraud_probability);
  const percentage = (probability * 100).toFixed(2);
  const flagged = result.prediction === 1;
  const body = $('result-body');
  body.className = `result-body result-result ${flagged ? 'flagged' : 'clear'}`;
  body.replaceChildren();
  const ring = document.createElement('div');
  ring.className = 'score-ring';
  ring.style.setProperty('--angle', `${Math.min(100, Math.max(0, probability * 100))}%`);
  const value = document.createElement('div');
  value.className = 'score-value';
  value.textContent = `${percentage}%`;
  const caption = document.createElement('small');
  caption.textContent = 'FRAUD PROBABILITY';
  value.append(caption);
  ring.append(value);
  const heading = document.createElement('h3');
  heading.textContent = flagged ? 'Review suggested' : 'Below review threshold';
  const description = document.createElement('p');
  description.textContent = flagged ? 'The model flagged this transaction for a closer human review.' : 'The model did not flag this transaction at its selected threshold.';
  const meta = document.createElement('div');
  meta.className = 'result-meta';
  const known = document.createElement('span');
  known.textContent = `Known example label: ${knownLabel === 1 ? 'fraud' : 'ordinary'}`;
  const version = document.createElement('span');
  version.textContent = `Model ${result.model_version}`;
  meta.append(known, version);
  body.append(ring, heading, description, meta);
  $('threshold-value').textContent = `${(Number(result.threshold) * 100).toFixed(2)}%`;
  $('model-version').textContent = `Version ${result.model_version}`;
}

async function predict() {
  clearError();
  if (!state.selected) return;
  const parsedAmount = Number(amount.value);
  if (!Number.isFinite(parsedAmount) || parsedAmount < 0) {
    showError('Enter a valid transaction amount of zero or more.');
    amount.focus();
    return;
  }
  const payload = { ...state.selected.features, Amount: parsedAmount };
  predictButton.disabled = true;
  predictButton.firstElementChild.textContent = 'Estimating risk…';
  try {
    const response = await fetch('/api/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    if (!response.ok) throw new Error(response.status === 503 ? 'The model is starting. Please retry in a moment.' : `Prediction failed (HTTP ${response.status}).`);
    const result = await response.json();
    renderResult(result, state.selected.known_label);
    if (!state.ready) checkApi();
  } catch (error) {
    showError(error.message || 'The prediction service is unavailable. Please retry.');
  } finally {
    predictButton.disabled = false;
    predictButton.firstElementChild.textContent = 'Estimate fraud risk';
  }
}

select.addEventListener('change', chooseExample);
predictButton.addEventListener('click', predict);
loadExamples();
checkApi();
