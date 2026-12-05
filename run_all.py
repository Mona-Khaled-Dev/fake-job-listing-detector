import os
import sys
import subprocess

project_folder = os.path.dirname(os.path.abspath(__file__))

steps = [
    ('src', 'clean.py'),
    ('models/decision_tree', 'train.py'),
    ('models/decision_tree', 'test.py'),
    ('models/k_means', 'train.py'),
    ('models/k_means', 'test.py'),
    ('models/naive_bayes', 'test.py'),
    ('models/naive_bayes', 'train.py'),
    ('models/naive_bayes', 'test.py'),
    ('models/neural_network', 'train.py'),
    ('models/neural_network', 'test.py'),
]

finished_steps = []
skipped_steps = []
failed_steps = []

for folder, file_name in steps:
    step_name = folder + '/' + file_name
    file_path = os.path.join(project_folder, folder, file_name)

    if not os.path.exists(file_path):
        skipped_steps.append(step_name)
        continue

    print('==========', step_name, '==========', flush=True)
    result = subprocess.run([sys.executable, file_name], cwd=os.path.join(project_folder, folder))

    if result.returncode == 0:
        finished_steps.append(step_name)
    else:
        failed_steps.append(step_name)

print()
print('finished:', finished_steps)
print('skipped (file not found):', skipped_steps)
print('failed:', failed_steps)