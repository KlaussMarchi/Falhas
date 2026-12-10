import papermill as pm
import nbformat
from traitlets.config import Config
from pathlib import Path
import os, re, json, sys

sys.path.append('..')
from Dataset.index import Normalization


# O KERNEL CONVERSA PELO TCP LOCAL CIFRADO COM CurveZMQ (O python3 DECLARA SUPORTE): SEM ISSO O ipykernel 7 AVISA QUE O TCP VAI SEM CRIPTOGRAFIA
ENCRYPTION = Config({'KernelManager': {'transport_encryption': 'auto'}})


def execute(path, parameters=None, cwd=None):
    p = Path(path)
    dir_path, name, ext = p.parent, p.stem, p.suffix
    print('etapa: ', name)

    os.makedirs('logs', exist_ok=True)
    out = os.path.join('logs', f'{name}_out{ext}')

    try:
        pm.execute_notebook(path, out, parameters=parameters or {}, kernel_name='python3', log_output=True, progress_bar=True, cwd=str(cwd or dir_path), config=ENCRYPTION)
    except Exception as e:
        print(f'Error executing {path}: {e}')


# OS model_N DE Model/Backup, PARA SABER QUAIS A RODADA GRAVOU
def getModels():
    return {name for name in os.listdir('../Model/Backup') if re.fullmatch(r'model_\d+', name)} if os.path.isdir('../Model/Backup') else set()


# O 3 - Predict SÓ NOS MODELOS DA RODADA: A MATRIZ DE CONFUSÃO, A ACURÁCIA, A ROC E AS OUTRAS MÉTRICAS DE TESTE VÃO PARA O test.<dataset> DO info.json
# DE CADA UM. NUMA CÓPIA, A CÉLULA DE CONFIGURAÇÃO (A QUE COMEÇA EM BASE_PATH) VIRA A DE PARÂMETROS, E O models, QUE ELA CALCULA DO MODELS, VAI JUNTO
def predict(models):
    nb     = nbformat.read('../Model/3 - Predict.ipynb', as_version=4)
    config = next(cell for cell in nb.cells if cell.cell_type == 'code' and cell.source.startswith('BASE_PATH'))
    config.metadata['tags'] = ['parameters']

    os.makedirs('logs', exist_ok=True)
    nbformat.write(nb, 'logs/3 - Predict.ipynb')
    execute('logs/3 - Predict.ipynb', {'MODELS': models, 'models': models}, cwd='../Model')
    os.remove('logs/3 - Predict.ipynb')


# GRAVA NO task.json SÓ O QUE FALTA TREINAR (DE UMA VEZ, PARA UMA INTERRUPÇÃO NUNCA DEIXAR O ARQUIVO PELA METADE): DEPOIS DE PARAR, BASTA RODAR DE NOVO
def save(pending):
    Path('task.tmp').write_text(json.dumps(pending, ensure_ascii=False, indent=4), encoding='utf-8')
    os.replace('task.tmp', 'task.json')


with open('task.json', 'r') as file:
    tasks = json.load(file)

left = []    # AS RODADAS QUE FICARAM COM ALGUM TRIAL POR FAZER

for i, task in enumerate(tasks):
    print(f'\n\nRodada {i+1}/{len(tasks)}')

    # O QUE O task.json GUARDA DE UMA RODADA INTERROMPIDA: OS TRIALS QUE FALTAM E OS MODELOS QUE ELA JÁ GRAVOU (SEM ELAS, A RODADA INTEIRA)
    trials  = list(task.pop('trials', range(int(task.get('n_trials') or 1))))
    trained = task.pop('trained', [])

    with open('info.json', 'w') as file:
        file.write(json.dumps(task, ensure_ascii=False, indent=4))

    print('info: ', task)
    dataset  = task.get('dataset')
    database = f"../Dataset/{dataset}/DataBase.csv"
    print(dataset)

    # O Format SÓ É PULADO QUANDO O DataBase.csv JÁ ESTÁ NO ESCALONAMENTO QUE A RODADA PEDE (SEM A COLUNA, É O MIN-MAX)
    formatted = os.path.exists(database) and Normalization.read(database) == task.get('scaling', Normalization.DEFAULT)

    if formatted and task.get('img_size') is None:
        print(f'Format pulado: {database} ja existe')
    else:
        execute(f"../Dataset/{dataset}/Format.ipynb")

    # CADA TRIAL QUE GRAVA O MODELO SAI DO task.json; O QUE DER ERRO (SEM MODELO NOVO) FICA PARA A PRÓXIMA
    pending = list(trials)

    for k, trial in enumerate(trials):
        print(f'\nTrial {k+1}/{len(trials)} (semente {42 + trial})')
        before = getModels()

        with open('info.json', 'w') as file:
            file.write(json.dumps({**task, 'trial': trial}, ensure_ascii=False, indent=4))

        execute("../Model/1 - Model.ipynb")
        new = sorted(getModels() - before, key=lambda name: int(name.split('_')[1]))

        if new:
            pending.remove(trial)
            trained += new

        save(left + [{**task, 'trials': pending, 'trained': trained}] + tasks[i+1:])

    if trained:
        predict(trained)

    left += [{**task, 'trials': pending}] if pending else []
    save(left + tasks[i+1:])
