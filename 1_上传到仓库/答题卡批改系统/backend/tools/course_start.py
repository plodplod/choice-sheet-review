"""Local-only services. Reuse the demonstration database. Never put credentials in the release."""
import os, sys, shutil, secrets, json, subprocess, time, socket, argparse
from pathlib import Path
import requests
from tools.course_train import ROOT

def busy(port):
    with socket.socket() as s:
        return not s.connect_ex(('127.0.0.1',port))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--home',default='course')
    parser.add_argument('--times',action='store_true')
    parser.add_argument('--trials',action='store_true')
    args=parser.parse_args()
    home=Path(args.home).resolve()
    home.mkdir(exist_ok=True,parents=True)
    path=home/'private.json'
    if not path.exists():
        if busy(18086):
            raise SystemExit('18086 already in use. Check --home.')
        cfg=dict(LABEL_STUDIO_URL='http://127.0.0.1:18086',LABEL_STUDIO_TOKEN=secrets.token_hex(20),
                 LABEL_STUDIO_PROJECT=1,account='demo@example.invalid',password=secrets.token_hex(16))
        path.write_text(json.dumps(cfg,indent=2),encoding='utf8')
    cfg=json.loads(path.read_text(encoding='utf-8-sig'))
    if cfg['LABEL_STUDIO_URL']!='http://127.0.0.1:18086':
        raise SystemExit('Local isolated demo only')
    print('Local login details:',path)
    children=[]
    def start(name,argv):
        with (home/(name+'.log')).open('ab') as log:
            children.append(subprocess.Popen(argv,stdout=log,stderr=subprocess.STDOUT,cwd=ROOT,
                env=dict(os.environ,COLLECT_ANALYTICS='false',STREAMLIT_BROWSER_GATHER_USAGE_STATS='false',
                         LABEL_STUDIO_DISABLE_ANALYTICS='true',LABEL_STUDIO_DISABLE_SIGNUP_WITHOUT_LINK='true'),
                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)))
    try:
        if not busy(18086):
            import sysconfig
            cli=shutil.which('label-studio') or str(Path(sysconfig.get_path('scripts',scheme='nt_user'))/'label-studio.exe')
            start('ls',[cli,'start','--no-browser','--internal-host','127.0.0.1','--port','18086',
                '--data-dir',str(home/'ls'),'--username',cfg['account'],'--password',cfg['password'],
                '--user-token',cfg['LABEL_STUDIO_TOKEN'],'--enable-legacy-api-token'])
        for _ in range(100):
            try:
                r=requests.get(cfg['LABEL_STUDIO_URL']+'/api/projects/',headers={'Authorization':'Token '+cfg['LABEL_STUDIO_TOKEN']},timeout=3)
                if r.ok:
                    break
            except requests.RequestException:
                pass
            time.sleep(1)
        else:
            raise SystemExit('Check local Label Studio credentials or ls.log')
        if args.trials or args.times:
            cmd=['tools.course_times',str(path)] if args.times else ['tools.course_loop',str(path),'trials']
            subprocess.run([sys.executable,'-B','-m',*cmd],check=True)
            if args.times:
                return
        if not busy(8100):
            start('api',[sys.executable,'-B','-m','tools.course_loop',str(path),'serve'])
        for _ in range(60):
            if busy(8100):
                break
            time.sleep(1)
        else:
            raise SystemExit('Check api.log')
        status=requests.get('http://127.0.0.1:8100/api/health',timeout=5).json()
        if not status.get('labelstudio') or 'K0' not in [v['version'] for v in status['models']]:
            raise SystemExit('Port 8100 belongs to a different server.')
        if not busy(18501):
            start('ui',[sys.executable,'-B','-m','streamlit','run','course_ui.py','--server.address',
                '127.0.0.1','--server.port','18501','--server.headless','true'])
        print('http://127.0.0.1:18501    http://127.0.0.1:18086')
        if children:
            print('Keep this window open. Ctrl+C stops services launched here.')
            while all(proc.poll() is None for proc in children):
                time.sleep(2)
    except KeyboardInterrupt:
        pass
    finally:
        for proc in reversed(children):
            if proc.poll() is None:
                if os.name=='nt':
                    subprocess.run(['taskkill','/T','/PID',str(proc.pid)],capture_output=True)
                if proc.poll() is None:
                    proc.terminate()
if __name__=='__main__':
    main()
