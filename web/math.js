/* Same equations and fixed parameters as forecast.py. No external dependencies. */
const MODEL_NAMES = ['seasonal_naive', 'seasonal_growth', 'ridge', 'kernel_ridge'];
const TARGET_NAMES = ['revenue', 'gross_profit'];
const MAX_FORECAST_HORIZON = 16;
const FORECAST_PERIODS = ['next', '2026', '2027', '2026-2027'];
function periodCode(period) {
  return Number(period.slice(0, 4)) * 4 + Number(period.at(-1)) - 1;
}
function periodLabel(code) { return Math.floor(code / 4) + 'Q' + (code % 4 + 1); }
function forecastWindow(rows, body) {
  const period = body.forecast_period ?? 'next', last = periodCode(rows.at(-1).period);
  if (!FORECAST_PERIODS.includes(period)) throw Error('Выберите ближайшие кварталы, 2026, 2027 или 2026–2027 годы');
  let horizon = Object.hasOwn(body, 'horizon') ? body.horizon : 4;
  let start = last + 1, end;
  if (period !== 'next') {
    const firstYear = period === '2026-2027' ? 2026 : Number(period);
    const lastYear = period === '2026-2027' ? 2027 : firstYear;
    start = Math.max(start, firstYear * 4);
    end = lastYear * 4 + 3;
    if (end <= last) throw Error('В выбранном году уже есть все факты. Выберите более поздний период');
    horizon = end - last;
  }
  if (!Number.isInteger(horizon) || horizon < 1 || horizon > MAX_FORECAST_HORIZON)
    throw Error('Горизонт от 1 до 16 кварталов. Для выбранного года загрузите более свежий ряд CSV');
  end ??= last + horizon;
  if (end > 9999 * 4 + 3) throw Error('Прогноз выходит за допустимый диапазон календаря');
  return {period, horizon, start, end, last};
}
function mean(a) { return a.reduce((x, y) => x + y, 0) / a.length; }
function median(a) {
  a = [...a].sort((x, y) => x - y);
  return (a[Math.floor((a.length - 1) / 2)] + a[Math.floor(a.length / 2)]) / 2;
}
function dot(a, b) { return a.reduce((s, v, i) => s + v * b[i], 0); }
function solve(A, b) {
  // Gaussian elimination with partial pivoting; do not form an explicit inverse.
  A = A.map((r, i) => [...r, b[i]]);
  const n = b.length;
  for (let i = 0; i < n; i++) {
    let p = i;
    for (let j = i + 1; j < n; j++) if (Math.abs(A[j][i]) > Math.abs(A[p][i])) p = j;
    [A[i], A[p]] = [A[p], A[i]];
    if (Math.abs(A[i][i]) < 1e-12) throw Error('Неустойчивая система уравнений');
    for (let j = i + 1; j < n; j++) {
      const f = A[j][i] / A[i][i];
      for (let k = i; k <= n; k++) A[j][k] -= f * A[i][k];
    }
  }
  const x = Array(n).fill(0);
  for (let i = n - 1; i >= 0; i--) x[i] = (A[i][n] - dot(A[i].slice(i + 1, n), x.slice(i + 1))) / A[i][i];
  return x;
}
function feature(z, t, q) {
  const g = z.slice(4).map((v, i) => v - z[i]), j = t - 4;
  return [g[j - 1], g[j - 2], g[j - 4], mean(g.slice(j - 4, j)),
    Math.sin(2 * Math.PI * q / 4), Math.cos(2 * Math.PI * q / 4)];
}
function modelForecast(values, model, params = {}, horizon = 4, startQuarter = 1) {
  if (!Array.isArray(values) || values.length < 12 || values.some(v => typeof v !== 'number' || !Number.isFinite(v) || v <= 0))
    throw Error('Для модели нужны положительные значения минимум за 12 кварталов');
  if (!MODEL_NAMES.includes(model)) throw Error('Неизвестная модель');
  if (!Number.isInteger(horizon) || horizon < 1 || horizon > MAX_FORECAST_HORIZON) throw Error('Горизонт от 1 до 16 кварталов');
  if (!Number.isInteger(startQuarter) || startQuarter < 1 || startQuarter > 4) throw Error('Начальный квартал от 1 до 4');
  const alpha = params.alpha ?? 1, gamma = params.gamma ?? 0.2;
  if (['ridge', 'kernel_ridge'].includes(model) && (!Number.isFinite(alpha) || alpha <= 0)) throw Error('Параметр α должен быть положительным');
  if (model === 'kernel_ridge' && (!Number.isFinite(gamma) || gamma <= 0)) throw Error('Параметр γ должен быть положительным');
  const hist = [...values], z = values.map(Math.log), q = t => (startQuarter - 1 + t) % 4 + 1;
  let X = [], y = [], mu = [], scale = [], intercept = 0, coef = [];
  if (model === 'ridge' || model === 'kernel_ridge') {
    for (let t = 8; t < z.length; t++) { X.push(feature(z, t, q(t))); y.push(z[t] - z[t - 4]); }
    mu = X[0].map((_, j) => mean(X.map(r => r[j])));
    scale = mu.map((m, j) => Math.sqrt(mean(X.map(r => (r[j] - m) ** 2))));
    scale = scale.map(x => x < 1e-10 ? 1 : x);
    X = X.map(r => r.map((v, j) => (v - mu[j]) / scale[j]));
    intercept = mean(y); y = y.map(v => v - intercept);
    if (model === 'ridge') {
      const A = mu.map((_, j) => mu.map((_, k) => X.reduce((s, r) => s + r[j] * r[k], 0) + (j === k ? alpha : 0)));
      const b = mu.map((_, j) => X.reduce((s, r, i) => s + r[j] * y[i], 0));
      coef = solve(A, b);
    } else {
      const K = X.map((r, i) => X.map((s, j) => Math.exp(-gamma * r.reduce((v, x, k) => v + (x - s[k]) ** 2, 0)) + (i === j ? alpha : 0)));
      coef = solve(K, y);
    }
  }
  const out = [];
  for (let h = 0; h < horizon; h++) {
    let g;
    if (model === 'seasonal_naive') g = 0;
    else if (model === 'seasonal_growth') g = median(hist.slice(-4).map((v, i) => Math.log(v) - Math.log(hist[hist.length - 8 + i])));
    else {
      const x = feature(hist.map(Math.log), hist.length, q(hist.length)).map((v, j) => (v - mu[j]) / scale[j]);
      g = intercept + (model === 'ridge' ? dot(x, coef) : dot(X.map(r => Math.exp(-gamma * r.reduce((s, v, j) => s + (v - x[j]) ** 2, 0))), coef));
    }
    if (!Number.isFinite(g) || Math.abs(g) > 5) throw Error('Модель дала неустойчивый прогноз');
    const value = hist.at(-4) * Math.exp(g);
    if (!Number.isFinite(value) || value <= 0) throw Error('Прогноз выходит за допустимый числовой диапазон');
    hist.push(value); out.push(value);
  }
  return out;
}
function validateData(rows) {
  if (!Array.isArray(rows) || rows.length < 28 || rows.length > 500) throw Error('Нужно от 28 до 500 кварталов');
  let prev = null;
  return rows.map(r => {
    if (!r || typeof r !== 'object' || typeof r.period !== 'string' || !/^\d{4}Q[1-4]$/.test(r.period)) throw Error('Формат периода: 2024Q1');
    const code = Number(r.period.slice(0, 4)) * 4 + Number(r.period.at(-1)) - 1;
    if (prev !== null && code !== prev + 1) throw Error('Кварталы должны идти подряд, без повторов и пропусков');
    prev = code;
    const v = {period: r.period};
    for (const k of TARGET_NAMES) {
      if (!['string', 'number'].includes(typeof r[k]) || (typeof r[k] === 'string' && !r[k].trim())) throw Error('Показатели должны быть конечными положительными числами');
      v[k] = Number(r[k]);
      if (!Number.isFinite(v[k]) || v[k] <= 0) throw Error('Показатели должны быть конечными положительными числами');
    }
    return v;
  });
}
function parseCSV(text) {
  if (typeof text !== 'string') throw Error('Не удалось прочитать CSV');
  const lines = text.replace(/^\uFEFF/, '').trim().split(/\r?\n/);
  if (lines[0].trim() !== 'period,revenue,gross_profit') throw Error('Нужен заголовок period,revenue,gross_profit');
  const numberPattern = /^[+\-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+\-]?\d+)?$/;
  const rows = lines.slice(1).map((line, i) => {
    const cells = line.split(',').map(v => v.trim());
    if (cells.length !== 3) throw Error(`Строка ${i + 2}: требуется ровно 3 столбца через запятую`);
    if (!cells.slice(1).every(v => numberPattern.test(v))) throw Error(`Строка ${i + 2}: используйте числа с десятичной точкой`);
    return {period: cells[0], revenue: Number(cells[1]), gross_profit: Number(cells[2])};
  });
  return validateData(rows);
}
function localForecast(body, data, research) {
  if (!body || typeof body !== 'object' || Array.isArray(body)) throw Error('Некорректный запрос');
  const rows = validateData(Object.hasOwn(body, 'rows') ? body.rows : data), target = body.target ?? 'revenue',
    model = body.model ?? 'ridge', shock = Object.hasOwn(body, 'shock') ? body.shock : 5;
  if (!TARGET_NAMES.includes(target) || !MODEL_NAMES.includes(model)) throw Error('Неизвестный показатель или модель');
  const window = forecastWindow(rows, body), horizon = window.horizon;
  if (typeof shock !== 'number' || !Number.isFinite(shock) || shock < 0 || shock > 30) throw Error('Стресс от 0 до 30%');
  const orig = JSON.stringify(rows) === JSON.stringify(data), params = orig ? research.targets[target].models[model].params : {alpha: 0.1, gamma: 0.05};
  const points = modelForecast(rows.map(r => r[target]), model, params, horizon, Number(rows[0].period.at(-1)));
  const last = window.last;
  const forecast = points.map((point, i) => {
    const code = last + i + 1;
    const minus = point * (1 - shock / 100), plus = point * (1 + shock / 100);
    if (![minus, plus].every(v => Number.isFinite(v) && v > 0)) throw Error('Стресс-прогноз выходит за допустимый числовой диапазон');
    return {period: periodLabel(code), point, stress_minus: minus, stress_plus: plus, step: i + 1};
  });
  return {rows, params, shock, original_dataset: orig, forecast,
    selected_forecast: forecast.filter(r => periodCode(r.period) >= window.start),
    forecast_period: window.period, horizon, long_horizon: horizon > 4,
    selection_start: periodLabel(window.start), selection_end: periodLabel(window.end),
    notice: horizon > 4 ? 'Дальний сценарный прогноз: точность на горизонтах более 4 кварталов не проверена. Метрики исследования X5 к этому горизонту не относятся.' : ''};
}
if (typeof module !== 'undefined') module.exports = {modelForecast, validateData, parseCSV, localForecast, feature, solve, forecastWindow, periodCode, periodLabel, MAX_FORECAST_HORIZON};
