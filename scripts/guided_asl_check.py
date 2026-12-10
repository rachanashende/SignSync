"""One bounded, self-reported webcam check. Prompts are NOT verified labels.

Only metrics and model outputs are saved. No image, video or landmark arrays.
Task modes are prompted explicitly; this does not test automatic task routing.
"""
import numpy as np

PLAN = [('idle1', 'idle', ''), ('book1', 'word', 'book'),
        ('drink1', 'word', 'drink'), ('you1', 'word', 'you'),
        ('fs1', 'fingerspelling', 'jazz'), ('fs2', 'fingerspelling', 'anna'),
        ('book2', 'word', 'book'), ('idle2', 'idle', '')]


class GuidedCheck:
    def __init__(self):
        self.started = None
        self.rows = [dict(prompt_id=pid, mode=mode, intended_prompt=target,
                         frames=0, eligible_frames=0, both_hand_frames=0, events=[])
                     for pid, mode, target in PLAN]

    def current(self, elapsed_seconds, ready):
        if self.started is None:
            if not ready:
                return None
            self.started = elapsed_seconds
        index = int((elapsed_seconds - self.started) // 8)
        return index if 0 <= index < len(self.rows) else None

    def finished(self, elapsed_seconds):
        return self.started is not None and elapsed_seconds - self.started >= 64

    def observe(self, index, eligible, packed):
        if index is None:
            return
        row = self.rows[index]; row['frames'] += 1
        row['eligible_frames'] += int(eligible)
        row['both_hand_frames'] += int(bool(packed.get('left_hand_present')) and bool(packed.get('right_hand_present')))

    def record(self, index, event):
        if index is not None:
            self.rows[index]['events'].append(event)

    def instruction(self, index):
        if index is None:
            return 'SETUP: show both hands and shoulders; no trial starts until framing passes'
        row = self.rows[index]
        if row['mode'] == 'idle':
            return 'IDLE: rest naturally. Do not sign.'
        if row['mode'] == 'fingerspelling':
            return f'FINGERSPELL {row["intended_prompt"].upper()} once; then hold still. Debug output only.'
        return f'Sign {row["intended_prompt"].upper()} once, then hold still with hands visible.'

    def summary(self):
        words = [r for r in self.rows if r['mode'] == 'word']
        accepted = [e for r in words for e in r['events'] if e.get('accepted')]
        correct_raw = sum(len(r['events']) == 1 and r['events'][0].get('predicted_label', '').lower() == r['intended_prompt'] for r in words)
        correct_accepted = sum(e.get('predicted_label', '').lower() == r['intended_prompt'] for r in words for e in r['events'] if e.get('accepted'))
        correct_accepted_prompts = sum(len(r['events']) == 1 and r['events'][0].get('accepted', False) and r['events'][0].get('predicted_label', '').lower() == r['intended_prompt'] for r in words)
        idle = [r for r in self.rows if r['mode'] == 'idle']
        for row in self.rows:
            row['framing_coverage'] = row['eligible_frames'] / max(1, row['frames'])
            row['engineering_eligible'] = row['eligible_frames'] >= 8 and row['framing_coverage'] >= .5
        observed = sum(bool(r['frames'] or r['events']) for r in words)
        return dict(scope='SELF_REPORTED_DEVELOPMENT_PROMPTS_NOT_INDEPENDENT_ASL_ACCURACY', trials=self.rows,
                    raw_word_prompt_agreement=correct_raw / len(words) if observed else None,
                    raw_agreement_rule='Exactly one released event with expected top label per word prompt; missing/multiple events count as no agreement',
                    accepted_event_prompt_agreement=correct_accepted / len(accepted) if accepted else None,
                    abstention_aware_prompt_agreement=correct_accepted_prompts / len(words) if observed else None,
                    accepted_word_events=len(accepted), word_prompts=len(words),
                    observed_word_prompts=observed, engineering_eligible_word_prompts=sum(r['engineering_eligible'] for r in words),
                    idle_accepted_events=sum(e.get('accepted', False) for r in idle for e in r['events']),
                    idle_observed_frames=sum(r['frames'] for r in idle),
                    verified_accuracy=None, verified_cer=None, wer=None, independent_signer=False,
                    missing_or_unverified='No qualified ASL execution/transcript/boundary labels, new signer or continuous sentence references',
                    automatic_task_routing=False, images_saved=False, video_saved=False, landmarks_saved=False)
