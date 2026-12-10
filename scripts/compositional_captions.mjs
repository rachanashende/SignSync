// Generic lexical drafts from actual recognized events. No expected text inputs.
const NUMBERS={THREE:3,EIGHT:8,THIRTY:30},PLACES={COLLEGE:'college',SCHOOL:'school',HOME:'home',WORK:'work'};
const VERBS={GO:'go',HELP:'help',LIKE:'like',NEED:'need',KNOW:'know',UNDERSTAND:'understand',DRINK:'drink',START:'start',STOP:'stop',WAIT:'wait'};
export function compose(events){
 const words=[],names=[];let pending='';
 for(const e of events){const token=e.token,source=e.source;
  if(source==='letter'){pending+=token;continue;}
  if(['letters','unassigned_fingerspelling'].includes(source)){names.push(token);pending='';continue;}
  const word=({AT:'AT_LOCATION','8':'EIGHT','30':'THIRTY','3':'THREE'})[token.toUpperCase()]||token.toUpperCase();
  if(!['IDLE','OTHER'].includes(word))words.push(word);
 }
 const name=names.length?names.at(-1):pending||null,subject=words.includes('ME')?'I':words.includes('YOU')?'You':null;
 let when=words.includes('TODAY')?'Today':words.includes('TOMORROW')?'Tomorrow':null;
 const place=name||[...words].reverse().map(w=>PLACES[w]).find(Boolean)||null,numbers=words.filter(w=>Object.hasOwn(NUMBERS,w)).map(w=>NUMBERS[w]),period=words.includes('MORNING')?'AM':null;
 let clock=null;
 if(numbers.length&&numbers[0]>=1&&numbers[0]<=12){clock=String(numbers[0]);if(numbers.length>=2&&numbers[1]>=0&&numbers[1]<=59)clock+=':'+String(numbers[1]).padStart(2,'0');if(period)clock+=' '+period;}
 const phrases=[],used=new Set([...Object.keys(NUMBERS),'ME','YOU','TODAY','TOMORROW','MORNING','TIME','NAME']);
 const arrivalOnly=words.includes('ARRIVE')&&!place;
 if(words.includes('AT_LOCATION')&&!arrivalOnly){
  phrases.push((subject==='I'?'I am at':subject?subject+' are at':'At')+(place?' '+place:' …'));used.add('AT_LOCATION');if(place)for(const p of Object.keys(PLACES))used.add(p);
 }else if(place){phrases.push((name&&words.includes('NAME')?'Name: ':'')+place);for(const p of Object.keys(PLACES))used.add(p);}
 if(words.includes('ARRIVE')){phrases.push((subject?subject+' arrive':'Arrival')+(clock?' at '+clock:''));used.add('ARRIVE');if(arrivalOnly)used.add('AT_LOCATION');}
 else if(clock)phrases.push('Time: '+clock);else if(numbers.length)phrases.push(numbers.join(' '));
 if(period&&!clock)phrases.push('Morning');
 const remaining=words.filter(w=>!used.has(w));
 if(remaining.length){let lexical=remaining.map(w=>VERBS[w]||w.toLowerCase().replaceAll('-',' ')).join(' ');if(VERBS[remaining[0]]&&subject)lexical=subject+' '+lexical;phrases.push(lexical[0].toUpperCase()+lexical.slice(1));}
 if(!phrases.length&&subject)phrases.push(subject+' …');
 if(!phrases.length&&when){phrases.push(when+' …');when=null;}
 if(when&&phrases.length)phrases[0]=when+' '+(phrases[0].startsWith('I ')?phrases[0]:phrases[0][0].toLowerCase()+phrases[0].slice(1));
 let text=phrases.join('; ');if(text&&!text.endsWith('…'))text+='.';
 const completeClock=clock&&numbers.length>=2&&period?clock:null;
 return {caption:text,recognized_name:name,recognized_time:completeClock,partial_time:clock,pending_fingerspelling:pending,partial:!!(pending||(clock&&!completeClock)||text.includes('…'))};
}
