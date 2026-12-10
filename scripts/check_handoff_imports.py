"""Run with python -I -B from an isolated handoff; no camera/models/network."""
import argparse,importlib,json,pathlib,sys,traceback

def run(root,output):
    root=root.resolve();scripts=root/'scripts';sys.dont_write_bytecode=True
    sys.path.insert(0,str(scripts));manifest=json.loads((root/'ml/final_targeted_v3/dependencies.json').read_text())
    import socket,urllib.request
    def forbidden(*a,**k):raise RuntimeError('Import check forbids network, camera, model loading, training and data arrays')
    socket.socket.connect=forbidden;socket.create_connection=forbidden;urllib.request.urlopen=forbidden
    import cv2,numpy,tensorflow as tf
    cv2.VideoCapture=forbidden;numpy.load=forbidden;tf.keras.models.load_model=forbidden;tf.keras.Model.fit=forbidden;tf.keras.Model.predict=forbidden
    passed=[];errors=[]
    for name in manifest['python_modules']:
        try:
            module=importlib.import_module(name);path=pathlib.Path(module.__file__).resolve()
            if path!=scripts/(name+'.py'):raise RuntimeError('Undeclared source origin '+str(path))
            passed.append(dict(module=name,path=str(path.relative_to(root))))
        except BaseException as error:errors.append(dict(module=name,error=type(error).__name__+': '+str(error),traceback=traceback.format_exc()))
    result=dict(passed=not errors,modules_checked=len(manifest['python_modules']),imported=passed,errors=errors,
        isolated=True,cwd=str(pathlib.Path.cwd()),python=sys.executable,project_local_fallback=False,camera_or_models_allowed=False)
    output.write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps({k:result[k] for k in ('passed','modules_checked','errors')}))
    return not errors

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=pathlib.Path,required=True);p.add_argument('--output',type=pathlib.Path,required=True);a=p.parse_args();sys.exit(not run(a.root,a.output))
