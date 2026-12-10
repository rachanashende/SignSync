"""Rule-based drafts from recognized tokens, not ASL translation or completion.

No prompts, dictionaries of names, expected sentences or missing sign insertion.
Unparsed recognized vocabulary remains visible as an honest lexical fragment.
"""
from clause_stream_engine import ClauseCaptions

NUMBERS={'THREE':3,'EIGHT':8,'THIRTY':30}
PLACES={'COLLEGE':'college','SCHOOL':'school','HOME':'home','WORK':'work'}
VERBS={'GO':'go','HELP':'help','LIKE':'like','NEED':'need','KNOW':'know','UNDERSTAND':'understand','DRINK':'drink','START':'start','STOP':'stop','WAIT':'wait'}

def compose(events):
    words=[];names=[];pending=''
    for e in events:
        token=e['token'];source=e['source']
        if source=='letter':pending+=token;continue
        if source in ('letters','unassigned_fingerspelling'):
            names.append(token);pending='';continue
        token={'AT':'AT_LOCATION','8':'EIGHT','30':'THIRTY','3':'THREE'}.get(token.upper(),token.upper())
        if token not in ('IDLE','OTHER'):words.append(token)
    name=names[-1] if names else pending or None
    subject='I' if 'ME' in words else 'You' if 'YOU' in words else None
    when='Today' if 'TODAY' in words else 'Tomorrow' if 'TOMORROW' in words else None
    place=name or next((PLACES[w] for w in reversed(words) if w in PLACES),None)
    numbers=[NUMBERS[w] for w in words if w in NUMBERS]
    period='AM' if 'MORNING' in words else None
    clock=None
    if numbers and 1<=numbers[0]<=12:
        clock=str(numbers[0])
        if len(numbers)>=2 and 0<=numbers[1]<=59:clock+=':'+str(numbers[1]).zfill(2)
        if period:clock+=' '+period
    phrases=[];used=set(NUMBERS)|{'ME','YOU','TODAY','TOMORROW','MORNING','TIME','NAME'}
    arrival_only='ARRIVE' in words and not place
    if 'AT_LOCATION' in words and not arrival_only:
        phrases.append((subject+' am at' if subject=='I' else subject+' are at' if subject else 'At')+(' '+place if place else ' …'))
        used.add('AT_LOCATION')
        if place:used.update(PLACES)
    elif place:
        phrases.append(('Name: ' if name and 'NAME' in words else '')+place)
        used.update(PLACES)
    if 'ARRIVE' in words:
        phrases.append((subject+' arrive' if subject else 'Arrival')+(' at '+clock if clock else ''))
        used.add('ARRIVE')
        if arrival_only:used.add('AT_LOCATION')
    elif clock:phrases.append('Time: '+clock)
    elif numbers:phrases.append(' '.join(str(v) for v in numbers))
    if period and not clock:phrases.append('Morning')
    remaining=[w for w in words if w not in used]
    if remaining:
        lexical=' '.join(VERBS.get(w,w.lower().replace('-',' ')) for w in remaining)
        if remaining[0] in VERBS and subject:lexical=subject+' '+lexical
        phrases.append(lexical[0].upper()+lexical[1:])
    if not phrases and subject:phrases.append(subject+' …')
    if not phrases and when:phrases.append(when+' …');when=None
    if when and phrases:phrases[0]=when+' '+phrases[0][0].lower()+phrases[0][1:] if not phrases[0].startswith('I ') else when+' '+phrases[0]
    text='; '.join(phrases)
    if text and not text.endswith('…'):text+='.'
    complete_clock=clock if len(numbers)>=2 and period else None
    return dict(caption=text,recognized_name=name,recognized_time=complete_clock,partial_time=clock,
        pending_fingerspelling=pending,partial=bool(pending or (clock and not complete_clock) or '…' in text))

class FlexibleCaptions(ClauseCaptions):
    def push(self,token,source,confidence):
        if not isinstance(token,str) or not token:return
        if source in ('letter','letters') and any(c not in 'BMSIT' for c in token):raise ValueError('Unsupported five-letter token')
        # Preserve engine state and output keys, but names need no location cue.
        super().push(token,source,confidence)
        if source=='letters':self.name=token;self.expect_name=False
    def snapshot(self):
        value=super().snapshot();value.update(compose(self.tokens))
        value['status']='EXPERIMENTAL_RULE_BASED_DRAFT_FROM_RECOGNIZED_TOKENS'
        value['limitations']='Rule-based lexical composition, not validated ASL translation. No inferred name, missing number, minute, meridiem or past tense. Personalized AT_LOCATION is unverified ASL.'
        if self.uncertain and value['caption']:value['caption']='[uncertain signs] '+value['caption']
        return value
