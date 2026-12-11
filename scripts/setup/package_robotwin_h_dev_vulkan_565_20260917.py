"""Extract ONLY 565.57.01 graphics userspace files; never install a driver."""
import argparse
import json
from pathlib import Path
import shutil
import tarfile

from scripts.setup.prepare_nvidia_vulkan_runtime import (
    FORMAT, DRIVER_LIBRARY_STEMS, _sha256, _validate_runtime,
)

VERSION = '565.57.01'
SOURCE_URL = ('https://developer.download.nvidia.com/compute/nvidia-driver/redist/'
              'nvidia_driver/linux-x86_64/nvidia_driver-linux-x86_64-565.57.01-archive.tar.xz')
REPO = Path(__file__).resolve().parents[2]
BASE = REPO/'artifacts/launch_bundles/robotwin_imagewam_full50_eval_20260910_r2_official/runtime/550.90.07'


def package(archive_path, output_root):
    runtime = output_root/VERSION
    runtime.mkdir(parents=True, exist_ok=False)
    library = runtime/'lib'; library.mkdir()
    required = {f'{stem}.so.{VERSION}' for stem in DRIVER_LIBRARY_STEMS}
    required.update({f'libGLX_nvidia.so.{VERSION}',f'libEGL_nvidia.so.{VERSION}'})
    files, aliases = {}, {}

    with tarfile.open(archive_path, 'r|xz') as archive:
        for member in archive:
            name = Path(member.name).name
            if not member.isfile() or any(p in ('lib32','compat32') for p in Path(member.name).parts):
                continue
            if name not in required and not name.startswith('libnvidia-egl-gbm.so.'):
                continue
            destination = library/name
            with destination.open('xb') as handle:
                shutil.copyfileobj(archive.extractfile(member), handle)
            destination.chmod(0o644)
            files[f'lib/{name}'] = dict(source=SOURCE_URL+'#'+member.name,
                size_bytes=destination.stat().st_size, sha256=_sha256(destination))
    missing = required-{p.name for p in library.iterdir()}
    if missing:
        raise ValueError(f'Missing matching graphics libraries: {sorted(missing)}')


    for soname in ('libEGL.so.1','libGLdispatch.so.0','libvulkan.so.1'):
        source = (BASE/'lib'/soname).resolve(strict=True)
        destination = library/source.name
        shutil.copyfile(source, destination); destination.chmod(0o644)
        files[f'lib/{source.name}'] = dict(source=str(source),size_bytes=destination.stat().st_size,
                                        sha256=_sha256(destination))
        if soname != source.name: aliases[soname] = source.name
    aliases.update({'libGLX_nvidia.so.0':f'libGLX_nvidia.so.{VERSION}',
                    'libEGL_nvidia.so.0':f'libEGL_nvidia.so.{VERSION}'})
    gbm = list(library.glob('libnvidia-egl-gbm.so.*'))
    if len(gbm) != 1:
        raise ValueError(f'Expected one EGL GBM library: {gbm}')
    if gbm[0].name != 'libnvidia-egl-gbm.so.1':
        aliases['libnvidia-egl-gbm.so.1'] = gbm[0].name
    for alias, target in aliases.items(): (library/alias).symlink_to(target)
    for name, soname in [('nvidia_icd.json','libGLX_nvidia.so.0'),('10_nvidia.json','libEGL_nvidia.so.0')]:
        value = json.loads((BASE/name).read_text())
        value['ICD']['library_path'] = str(runtime/'lib'/soname)
        (runtime/name).write_text(json.dumps(value,indent=2)+'\n')
    manifest = dict(format=FORMAT,driver_version=VERSION,immutable_after_publish=True,
        kernel_modules_included=False,libcuda_included=False,aliases=aliases,files=files,
        source_url=SOURCE_URL,archive_name=archive_path.name,
        installed_system_driver=False,gpu_rendering_tested=False)
    (runtime/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    for path in [runtime,library]: path.chmod(0o755)
    for name in ('manifest.json','nvidia_icd.json','10_nvidia.json'): (runtime/name).chmod(0o644)
    _validate_runtime(runtime, expected_version=VERSION)
    return runtime


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',required=True,type=Path)
    parser.add_argument('--output-root',type=Path,default=REPO/'artifacts/runtime/robotwin-h-dev')
    args=parser.parse_args()
    print(package(args.archive,args.output_root.absolute()))
