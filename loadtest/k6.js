// Closed-loop load: VUS clients send requests back to back for DURATION.
import http from 'k6/http';
import { check } from 'k6';

const BASE = __ENV.BASE_URL || 'http://localhost:8080';
const URL = `${BASE}/v2/models/mnist-12/infer`;

export const options = {
  vus: Number(__ENV.VUS || 16),
  duration: __ENV.DURATION || '30s',
  summaryTrendStats: ['avg', 'p(50)', 'p(95)', 'p(99)', 'max'],
  thresholds: { http_req_failed: ['rate==0'], checks: ['rate==1'] },
};

// Pre-built random images, so that the generator does not spend CPU on JSON.
const bodies = Array.from({ length: 32 }, (_, i) =>
  JSON.stringify({
    id: String(i),
    inputs: [
      {
        name: 'Input3',
        shape: [1, 1, 28, 28],
        datatype: 'FP32',
        data: Array.from({ length: 784 }, () => Math.floor(Math.random() * 256)),
      },
    ],
  }),
);

export default function () {
  const res = http.post(URL, bodies[__ITER % bodies.length], {
    headers: { 'Content-Type': 'application/json' },
  });
  check(res, { 'status is 200': (r) => r.status === 200 });
}
