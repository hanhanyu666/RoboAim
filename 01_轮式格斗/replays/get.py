"""Retrieve one RoboAim match, or a whole replay pack."""
import argparse
import csv
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import tempfile
import urllib.request
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PREFIX = 'https://github.com/hanhanyu666/RoboAim/releases/download/'


def digest(file):
    h = hashlib.sha256()
    with file.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def safe_target(root, relative):
    parts = PurePosixPath(relative).parts
    if not parts or parts[0] != 'output' or '..' in parts or '\\' in relative or ':' in relative:
        raise ValueError(f'不安全的路径 {relative}')
    path = root.joinpath(*parts)
    if not path.resolve().is_relative_to(root.resolve()) or path.is_symlink():
        raise ValueError(f'目标越界 {relative}')
    return path


def restore(pack, path, root, match=None):
    if path.stat().st_size != pack['bytes'] or digest(path) != pack['sha256']:
        raise ValueError(f"分卷校验失败 {pack['name']}")
    with ZipFile(path) as archive:
        if sorted(archive.namelist()) != sorted(pack['files']):
            raise ValueError('分卷目录与清单不一致')
        for member, sha in pack['files'].items():
            if match and PurePosixPath(member).name != match:
                continue
            dest = safe_target(root, 'output/history/' + pack['name'].removeprefix('RoboAim-').rsplit('-', 1)[0] + '/' + PurePosixPath(member).name)
            if dest.exists():
                if digest(dest) != sha:
                    raise FileExistsError(f'保留本地改动，请换用另一目录 {dest}')
                print('已校验', dest)
                continue
            dest.parent.mkdir(exist_ok=True, parents=True)
            with tempfile.TemporaryDirectory(dir=dest.parent) as td:
                staged = Path(td) / 'data'
                with archive.open(member) as src, staged.open('xb') as out:
                    shutil.copyfileobj(src, out)
                if digest(staged) != sha:
                    raise ValueError(f'文件校验失败 {member}')
                with staged.open('rb') as src, dest.open('xb') as out:
                    shutil.copyfileobj(src, out)
            print('已还原', dest)



def main():
    parser = argparse.ArgumentParser(description='按队名查询比赛，按局号或分卷名取回回放。')
    parser.add_argument('round', nargs='?', choices=['R1', 'R2', 'R3', 'guest-1', 'guest-2'])
    parser.add_argument('pair', nargs='?', type=int)
    parser.add_argument('game', nargs='?', type=int)
    parser.add_argument('--find', help='按队名或车型搜索')
    parser.add_argument('--pack', help='取回完整 ZIP 分卷，例如 RoboAim-R1-01.zip')
    parser.add_argument('--local', type=Path, help='读取已下载的分卷')
    parser.add_argument('--root', type=Path, default=ROOT, help='解压位置，默认赛包根目录（01_轮式格斗/，即 run.py 所在目录）')
    args = parser.parse_args()
    if args.find:
        with (HERE / 'matches.csv').open(encoding='utf-8-sig', newline='') as stream:
            for row in list(csv.reader(stream))[1:]:
                if args.round and row[0] != args.round:
                    continue
                if any(args.find.casefold() in team.casefold() for team in row[1:3]):
                    print(row[0], row[1], 'vs', row[2], row[5], row[6])
        return
    match = None
    name = args.pack
    if args.round and args.pair and args.game:
        if name:
            parser.error('请选择单局或分卷其中一种')
        match = f'pair-{args.pair:02d}-game-{args.game:02d}.json.gz'
    elif not name and args.local:
        name = args.local.name
    elif not name:
        parser.error('例如 python replays/get.py R1 11 1')
    for manifest, tag in [('replays.json', 's01-replays')]:
        for pack in json.loads((HERE / manifest).read_text(encoding='utf8')):
            if name and pack['name'] != name:
                continue
            if match and (not pack['name'].startswith('RoboAim-' + args.round + '-')
                          or not any(PurePosixPath(p).name == match for p in pack['files'])):
                continue
            if args.local:
                restore(pack, args.local, args.root, match)
            else:
                args.root.mkdir(exist_ok=True, parents=True)
                with tempfile.TemporaryDirectory(dir=args.root) as td:
                    path = Path(td) / pack['name']
                    url = PREFIX + tag + '/' + pack['name']
                    print('下载', url, flush=True)
                    with urllib.request.urlopen(url, timeout=180) as src, path.open('xb') as out:
                        shutil.copyfileobj(src, out)
                    restore(pack, path, args.root, match)
            return
    parser.error('没有找到指定对局或分卷，请核对 matches.csv 或分卷清单')


if __name__ == '__main__':
    main()
