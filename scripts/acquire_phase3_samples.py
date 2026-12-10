"""Pinned, budgeted Phase3 acquisitions. Default dry-run; no training/TEST access.

--download is explicit. Representative plans are capped at128MiB and five items.
Full-TRAIN acquisition additionally requires a separate full_train authorization,
explicit --allow-full and sufficient declared disk space. Never run it implicitly.
"""
import argparse
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

ROOT=Path(__file__).resolve().parents[1]
HOSTS={'www.kaggle.com','storage.googleapis.com','storage.googleapis.com:443','drive.google.com',
       'drive.usercontent.google.com','docs.google.com','raw.githubusercontent.com','how2sign.github.io'}
TEST_TOKEN=re.compile(r'(^|[/_\-.])test([/_\-.]|$)',re.I)


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def safe_target(relative,root=None):
    root=ROOT if root is None else root
    if '\\' in relative or ':' in relative or '..' in Path(relative).parts:raise ValueError('Unsafe destination')
    target=(root/relative).resolve();base=(root/'dataset/phase3/raw').resolve()
    if not target.is_relative_to(base):raise ValueError('Destination must stay under dataset/phase3/raw')
    return target


def check_url(url):
    parsed=urllib.parse.urlsplit(url)
    if parsed.scheme!='https' or parsed.hostname not in HOSTS or parsed.username or parsed.password:
        raise ValueError('Only verified HTTPS release hosts allowed')


class SafeRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,request,fp,code,msg,headers,newurl):
        check_url(newurl)
        return super().redirect_request(request,fp,code,msg,headers,newurl)


def validate_plan(plan):
    if plan.get('schema')!='phase3-acquisition-v1':raise ValueError('Unknown acquisition plan')
    auth=plan['authorization']
    if auth.get('purpose')!='local_noncommercial_research' or auth.get('status')!='approved':
        raise ValueError('Explicit approved research authorization required')
    if auth.get('scope') not in ('representative','full_train'):raise ValueError('Unknown authorized scope')
    ids=set();destinations=set()
    for item in plan['items']:
        if item['id'] in ids or item['destination'] in destinations:raise ValueError('Duplicate asset/destination')
        ids.add(item['id']);destinations.add(item['destination'])
        if item['source_id'] not in auth['sources']:raise ValueError('Source outside authorization')
        if item['split'] not in ('train','val','shared'):raise ValueError('TEST/unknown assets blocked')
        if item['split']=='shared' and item['kind'] not in ('license','documentation'):raise ValueError('Mixed-split payload blocked')
        if TEST_TOKEN.search(item['source_path']):raise ValueError('TEST content blocked')
        if item['kind'] not in ('license','documentation','metadata','video'):raise ValueError('Unvalidated asset kind')
        if not 0<item['max_bytes']<=auth['max_total_bytes']:raise ValueError('Invalid per-asset budget')
        if item.get('expected_bytes') is not None and not 0<item['expected_bytes']<=item['max_bytes']:
            raise ValueError('Expected size exceeds cap')
        safe_target(item['destination']);check_url(item['url'])
        if not re.fullmatch('[a-f0-9]{64}',item.get('license_evidence_sha256','')):raise ValueError('Pinned license evidence required')
        if item.get('sha256') and not re.fullmatch('[a-f0-9]{64}',item['sha256']):raise ValueError('Invalid expected digest')


def validate_payload(path,item):
    size=path.stat().st_size
    if not 0<size<=item['max_bytes']:raise ValueError('Empty/oversize payload')
    if item.get('expected_bytes') is not None and size!=item['expected_bytes']:raise ValueError('Catalog byte count mismatch')
    if item.get('sha256') and sha(path)!=item['sha256']:raise ValueError('Pinned SHA256 mismatch')
    if item.get('md5'):
        h=hashlib.md5(usedforsecurity=False)
        with path.open('rb') as stream:
            for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
        if h.hexdigest()!=item['md5']:raise ValueError('Publisher MD5 mismatch')
    with path.open('rb') as f:prefix=f.read(512).lstrip().lower()
    if prefix.startswith((b'<!doctype html',b'<html')):raise ValueError('HTML/login/error response, not an asset')
    if item['kind']=='metadata' and item['source_path'].endswith('.json'):
        with path.open(encoding='utf-8') as f:json.load(f)
    if item['kind']=='video':
        from inspect_videos import inspect_video
        info=inspect_video(path)
        if not info['valid'] or not info['fps'] or not info['total_frame_count']:raise ValueError('Incomplete/invalid video: '+info['errors'])
        return info
    return dict(bytes=size)


def fetch(item,target,timeout,cap,opener=None):
    """Stream one file into an owned .part; no auth/cookie/access-control workarounds."""
    opener=opener or urllib.request.build_opener(SafeRedirect())
    part=target.with_name(target.name+'.part')
    if part.exists():raise FileExistsError('Existing partial preserved; inspect before retry: '+str(part))
    started=time.monotonic();received=0;created=False
    try:
        request=urllib.request.Request(item['url'],headers={'User-Agent':'ASL-Phase3-local-research/1.0'})
        with opener.open(request,timeout=timeout) as response:
            check_url(response.url)
            length=response.headers.get('Content-Length')
            if length and int(length)>cap:raise ValueError('Content-Length exceeds transfer budget')
            with part.open('xb') as stream:
                created=True
                while True:
                    if time.monotonic()-started>max(60,timeout*4):raise TimeoutError('Transfer wall-clock budget exceeded')
                    read=getattr(response,'read1',response.read)
                    block=read(min(64*1024,cap-received+1))
                    if not block:break
                    received+=len(block)
                    if received>cap:raise ValueError('Stream exceeds transfer budget')
                    stream.write(block)
        info=validate_payload(part,item)
        if target.exists():raise FileExistsError('Destination appeared during acquisition; preserved')
        os.replace(part,target)
        return dict(bytes=received,sha256=sha(target),validation=info)
    finally:
        if created and part.exists():part.unlink()  # Only this call's owned incomplete file, never source assets.


def run(plan,download=False,limit=3,max_total=128*1024*1024,timeout=20,retries=1,report=None,allow_full=False):
    validate_plan(plan);auth=plan['authorization']
    if allow_full and auth['scope']!='full_train':raise ValueError('Full acquisition needs NEW explicit full_train authorization')
    if auth['scope']=='full_train' and not allow_full:raise ValueError('Full plan requires explicit --allow-full')
    if auth['scope']=='representative' and (limit>5 or max_total>128*1024*1024):raise ValueError('Representative cap is five assets/128MiB')
    if limit<1 or max_total<1 or not 1<=timeout<=120 or not 0<=retries<=2:raise ValueError('Invalid bounds')
    selected=plan['items'][:limit]
    budget=min(max_total,auth['max_total_bytes'])
    if sum(i.get('expected_bytes') or i['max_bytes'] for i in selected)>budget:raise ValueError('Selected assets exceed declared budget')
    if shutil.disk_usage(ROOT).free<2*budget+1024*1024*1024:raise ValueError('Insufficient disk: keep2x transfer budget +1GiB reserve')
    if not download:
        return [dict(id=i['id'],status='DRY_RUN',url=i['url'],destination=i['destination'],max_bytes=i['max_bytes']) for i in selected]
    if report is None:raise ValueError('Persistent report required')
    report=Path(report);report.parent.mkdir(parents=True,exist_ok=True)
    history=[json.loads(line) for line in report.read_text(encoding='utf-8').splitlines() if line] if report.exists() else []
    results=[];used=0
    for item in selected:
        target=safe_target(item['destination']);target.parent.mkdir(parents=True,exist_ok=True)
        base=dict(asset_id=item['id'],source_id=item['source_id'],source_path=item['source_path'],split=item['split'],
                  destination=item['destination'],url=item['url'],utc=datetime.now(timezone.utc).isoformat())
        for attempt in range(retries+1):
            transferred=0
            try:
                if target.exists():
                    digest=sha(target)
                    receipts=[r for r in history if r.get('status') in ('REUSED','DOWNLOADED') and
                              r.get('source_path')==item['source_path'] and r.get('destination')==item['destination']]
                    expected=item.get('sha256') or (receipts[-1]['sha256'] if receipts else None)
                    if not expected or digest!=expected:raise ValueError('Existing file lacks matching source receipt/digest; preserved')
                    info=validate_payload(target,item);out=dict(base,status='REUSED',bytes=target.stat().st_size,sha256=digest,validation=info)
                else:
                    details=fetch(item,target,timeout,min(item['max_bytes'],budget-used));transferred=details['bytes']
                    out=dict(base,status='DOWNLOADED',**details)
                out['attempt']=attempt+1
            except (OSError,ValueError,TimeoutError) as error:
                # Reserve the whole failed attempt cap so retries can never silently exceed the plan budget.
                transferred=min(item['max_bytes'],budget-used)
                out=dict(base,status='FAILED',attempt=attempt+1,error=str(error),http_status=getattr(error,'code',None))
            used+=transferred
            with report.open('a',encoding='utf-8') as f:f.write(json.dumps(out,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())
            print(json.dumps({k:out[k] for k in ('asset_id','status','attempt')}),flush=True)
            permanent=out.get('http_status') in (400,401,403,404,410) or isinstance(out.get('error'),str) and any(s in out['error'] for s in ('HTML','budget','preserved','mismatch'))
            if out['status']!='FAILED' or permanent or attempt==retries or used>=budget:break
            time.sleep(.75)
        results.append(out)
        if used>=budget:break
    return results


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--plan',type=Path,required=True)
    modes=p.add_mutually_exclusive_group();modes.add_argument('--download',action='store_true');modes.add_argument('--dry-run',action='store_true')
    p.add_argument('--limit',type=int,default=3);p.add_argument('--max-total-mib',type=int,default=128)
    p.add_argument('--timeout',type=int,default=20);p.add_argument('--retries',type=int,default=1)
    p.add_argument('--report',type=Path);p.add_argument('--allow-full',action='store_true')
    a=p.parse_args(argv);plan=json.loads(a.plan.read_text(encoding='utf-8-sig'))
    result=run(plan,a.download,a.limit,a.max_total_mib*1024*1024,a.timeout,a.retries,a.report,a.allow_full)
    print(json.dumps(result,indent=2));return int(any(r['status']=='FAILED' for r in result))


if __name__=='__main__':
    try:sys.exit(main())
    except (OSError,ValueError,KeyError) as e:print('ERROR: '+str(e),file=sys.stderr);sys.exit(1)
