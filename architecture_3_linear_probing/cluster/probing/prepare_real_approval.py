"""Record only an operator's actual Train/Validation approval; never authorize test."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path

from src.probing.util import RESEARCH_COMMAND, atomic_json, digest, read_json, require, yaml_config
from src.probing.adapter import TEAM_MANIFEST_V1, TEAM_PROTOCOL_COMMIT

p=argparse.ArgumentParser()
p.add_argument('--authorize',required=True)
p.add_argument('--approved-by',required=True)
p.add_argument('--approval-reference',required=True)
p.add_argument('--steward-partition-approved',action='store_true',required=True)
p.add_argument('--random-weights-approved',action='store_true',required=True)
a=p.parse_args()
require(a.authorize==RESEARCH_COMMAND,'Explicit real-run authorization required')
require(bool(a.approved_by.strip()) and bool(a.approval_reference.strip()),'Actual approval provenance required')
private=Path(os.environ['TS_PRIVATE']).resolve()
source=Path(os.environ['TS_BAR_MANIFEST_DIR']).resolve()
path=Path(os.environ['TS_APPROVAL']).resolve()
require(path.is_relative_to(private),'Approval must remain private')
record=read_json(path)
require(record.get('private_processing_approved') is False and record.get('frozen_manifest_sha256') is None,
        'Existing authorization or projection found; do not overwrite it')
require(record.get('canonical_manifest_sha256')==TEAM_MANIFEST_V1,'Unexpected canonical manifest hash')
record.update(private_processing_approved=True, approved_by=a.approved_by,
              approval_reference=a.approval_reference, private_root=str(private),
              manifest_steward_partition_authorized=a.steward_partition_approved,
              canonical_manifest_source=str(source),
              canonical_manifest_reference=f'Approved TraitScope PANDORA benchmark, bar commit {TEAM_PROTOCOL_COMMIT}',
              extract_config_sha256=digest(yaml_config(Path(os.environ['TS_CONFIG']))),
              probe_config_sha256=digest(yaml_config(Path(os.environ['TS_PROBE_CONFIG']))),
              random_weights_approved=a.random_weights_approved)
atomic_json(path,record)
print(json.dumps({'approval_recorded':True,'scope':'train/validation only; no heldout authorization',
                  'canonical_manifest_sha256':TEAM_MANIFEST_V1,'extract_config_sha256':record['extract_config_sha256'],
                  'probe_config_sha256':record['probe_config_sha256']}))
