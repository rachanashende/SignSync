import test from 'node:test';
import assert from 'node:assert/strict';
import { CAPTION_THRESHOLD, captionFor, hasHands } from '../extension/lib/segment_caption.js';

const labels = { index_to_class: ['hello', 'help', 'yes'] };

test('confident prediction becomes a caption', () => {
  assert.equal(captionFor([0.05, 0.9, 0.05], labels).label, 'help');
});

test('low confidence is unsure', () => {
  assert.equal(captionFor([0.4, 0.35, 0.25], labels).status, 'unsure');
});

test('threshold is the 0.60 demo setting and the boundary is inclusive', () => {
  assert.equal(CAPTION_THRESHOLD, 0.6);
  assert.equal(captionFor([0.6, 0.3, 0.1], labels).status, 'caption');
  assert.equal(captionFor([0.59, 0.3, 0.11], labels).status, 'unsure');
  assert.equal(captionFor([0.65, 0.25, 0.1], labels, 0.7).status, 'unsure'); // explicit threshold still wins
});

test('bad model output is an error', () => {
  for (const bad of [null, [1, 0], [NaN, 0, 1], [5, 1, 1]]) {
    assert.equal(captionFor(bad, labels).status, 'error');
  }
});

test('detects whether any hand was seen', () => {
  const features = new Float32Array(60 * 149);
  assert.equal(hasHands(features), false);
  features[3 * 149 + 145] = 1;
  assert.equal(hasHands(features), true);
});
