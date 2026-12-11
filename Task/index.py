import papermill as pm
import nbformat
from traitlets.config import Config
from threading import Thread
from pathlib import Path
from tqdm import tqdm
import os, re, json


# UM RODADOR DE NOTEBOOKS PELO PAPERMILL: O cwd EM base_path, O TCP DO KERNEL CIFRADO, A BARRA DE CÉLULAS OPCIONAL E NADA GRAVADO DO EXECUTADO
class NotebookRunner:
    ENCRYPTION = Config({'KernelManager': {'transport_encryption': 'auto'}})    # SEM ISSO O ipykernel 7 AVISA QUE O TCP VAI SEM CRIPTOGRAFIA

    def __init__(self, base_path='../Model'):
        self.base_path = base_path

    # UM NOTEBOOK PELO NOME (DENTRO DE base_path) OU JÁ CARREGADO; False QUANDO ELE PARA NUM ERRO, QUE É MOSTRADO
    def run(self, notebook, parameters=None, progress_bar=True):
        source = f'{self.base_path}/{notebook}' if isinstance(notebook, str) else notebook

        try:
            pm.execute_notebook(source, None, parameters=parameters or {}, kernel_name='python3', log_output=False, progress_bar=progress_bar, cwd=self.base_path, config=self.ENCRYPTION)
        except Exception as error:
            print(f'erro em {notebook if isinstance(notebook, str) else "notebook"}: {getattr(error, "ename", type(error).__name__)}: {getattr(error, "evalue", error)}')
            return False

        return True


# CADA TRIAL QUE GRAVA MODELO SAI NA HORA (A RODADA INTERROMPIDA FICA COM OS trials QUE FALTAM E OS MODELOS JÁ FEITOS EM trained), ENTÃO RODAR DE NOVO CONTINUA DE ONDE PAROU
class PipelineLoader:
    POLL = 5    # SEGUNDOS ENTRE AS LEITURAS DO progress.json

    def __init__(self, runner, path='task.json'):
        self.runner   = runner
        self.path     = path
        self.progress = f'{runner.base_path}/progress.json'

    def update(self):
        tasks = json.load(open(self.path))
        left  = []    # AS RODADAS QUE FICARAM COM ALGUM TRIAL POR FAZER

        for i, task in enumerate(tasks):
            trials  = list(task.pop('trials', range(int(task.get('n_trials') or 1))))
            trained = task.pop('trained', [])
            pending = list(trials)
            print(f"\nRodada {i + 1}/{len(tasks)}: {task['network']} · {task['dataset']} · data_filter {json.dumps(task.get('data_filter'))} · {task['loss']}")

            for trial in trials:
                print(f'trial {trial} (semente {42 + trial})')
                before = self.getModels()

                with open('info.json', 'w') as file:
                    file.write(json.dumps({**task, 'trial': trial}, ensure_ascii=False, indent=4))

                if self.runner.run('1 - Format.ipynb'):
                    self.train(task.get('epochs', 100))

                new = sorted(self.getModels() - before, key=lambda name: int(name.split('_')[1]))

                if new:
                    pending.remove(trial)
                    trained += new

                self.save(left + [{**task, 'trials': pending, 'trained': trained}] + tasks[i + 1:])

            if trained:
                self.predict(trained)

            left += [{**task, 'trials': pending}] if pending else []
            self.save(left + tasks[i + 1:])

    # O 2 - Model NUMA THREAD, COM A BARRA DAS ÉPOCAS PELO progress.json QUE ELE GRAVA NO FIM DE CADA UMA (O DE UM TREINO ANTERIOR É APAGADO ANTES)
    def train(self, epochs):
        job = Thread(target=self.runner.run, args=('2 - Model.ipynb',), kwargs={'progress_bar': False})
        bar = tqdm(total=epochs, desc='treino', unit='época')

        if os.path.exists(self.progress):
            os.remove(self.progress)

        job.start()

        while job.is_alive():
            job.join(self.POLL)

            try:
                state = json.load(open(self.progress))
            except (FileNotFoundError, json.JSONDecodeError):    # AINDA NÃO GRAVADO, OU NO MEIO DA GRAVAÇÃO
                continue

            bar.n = state['epoch']
            bar.set_postfix(val_iou=f"{state['val_iou']:.3f}", train_loss=f"{state['train_loss']:.4f}")

        bar.close()

    def getModels(self):
        folder = f'{self.runner.base_path}/Backup'
        return {name for name in os.listdir(folder) if re.fullmatch(r'model_\d+', name)} if os.path.isdir(folder) else set()

    # A CÉLULA DE CONFIGURAÇÃO (A QUE COMEÇA EM BASE_PATH) VIRA A DE PARÂMETROS E O models, QUE ELA CALCULA DO MODELS, PASSA PARA A CÉLULA SEGUINTE
    def predict(self, models):
        nb     = nbformat.read(f'{self.runner.base_path}/4 - Predict.ipynb', as_version=4)
        config = next(cell for cell in nb.cells if cell.cell_type == 'code' and cell.source.startswith('BASE_PATH'))
        head   = config.source.index('\nmodels = ')
        nb.cells.insert(nb.cells.index(config) + 1, nbformat.v4.new_code_cell(config.source[head:].strip()))
        config.source = config.source[:head].strip()
        config.metadata['tags'] = ['parameters']
        self.runner.run(nb, {'MODELS': models})

    # GRAVA DE UMA VEZ SÓ O QUE FALTA TREINAR, PARA UMA INTERRUPÇÃO NUNCA DEIXAR O task.json PELA METADE
    def save(self, pending):
        Path(f'{self.path}.tmp').write_text(json.dumps(pending, ensure_ascii=False, indent=4), encoding='utf-8')
        os.replace(f'{self.path}.tmp', self.path)


runner   = NotebookRunner('../Model')
pipeline = PipelineLoader(runner)
pipeline.update()
