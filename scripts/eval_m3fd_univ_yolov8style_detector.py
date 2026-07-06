#!/usr/bin/env python3
from __future__ import annotations
import argparse

def main():
 p=argparse.ArgumentParser(); p.add_argument('--weights',required=True); p.add_argument('--modality',choices=['visible','infrared','rgb_ir'],default='visible'); p.add_argument('--fusion',choices=['early','feature'],default='feature'); p.add_argument('--univ-weights'); p.parse_args(); raise NotImplementedError('UNIV M3FD evaluation is reserved for the next implementation step; see docs/M3FD_RGBT_DETECTION.md.')
if __name__=='__main__': raise SystemExit(main())
