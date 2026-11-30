"""NMT Studio — offline Windows desktop application."""
from pathlib import Path
import csv, json, os, sqlite3, sys, traceback
from datetime import datetime, timezone
from PySide6.QtCore import Qt, QObject, Signal, QRunnable, QThreadPool, QSettings
from PySide6.QtGui import QPixmap, QFont, QIcon, QColor, QPalette, QSyntaxHighlighter, QTextCharFormat
from PySide6.QtWidgets import (QApplication,QMainWindow,QWidget,QVBoxLayout,QHBoxLayout,QGridLayout,QLabel,QPushButton,QPlainTextEdit,QComboBox,QSpinBox,QCheckBox,QListWidget,QStackedWidget,QTableWidget,QTableWidgetItem,QHeaderView,QScrollArea,QFrame,QMessageBox,QFileDialog,QLineEdit,QTabWidget,QAbstractItemView,QProgressBar,QSizePolicy)

NAMES=['LSTM','Bahdanau','Transformer']
LABELS={'LSTM':'Seq2Seq LSTM','Bahdanau':'LSTM Bahdanau','Transformer':'Transformer Main'}
RES=Path(__file__).resolve().parent/'evaluation'
HOME=Path(sys.executable).resolve().parent if getattr(sys,'frozen',False) else Path(__file__).resolve().parent.parent
DATA=Path(os.environ.get('LOCALAPPDATA',str(Path.home()/'.local/share')))/'NMT_Studio'
DATA.mkdir(parents=True,exist_ok=True)
ASSETS=Path(__file__).resolve().parent/'assets'
THEMES={
    'Light': dict(bg='#f1f5fa',surface='#ffffff',field='#ffffff',text='#182b44',muted='#536b86',line='#cbd8e7',alt='#edf3fa',header='#e1ebf7',accent='#2864aa',hover='#1c4e89',selected='#d6e7ff',select_text='#14243c',unk='#a5470b'),
    'Dark': dict(bg='#101a2a',surface='#19283b',field='#142135',text='#e3edf9',muted='#adbed3',line='#3b526d',alt='#22344b',header='#293e59',accent='#2d6eb5',hover='#367dc9',selected='#355b83',select_text='#ffffff',unk='#ffb66c')}

def stylesheet(theme):
    c=THEMES[theme]
    return f"""
    QMainWindow,QWidget {{background:{c['bg']};color:{c['text']};font-family:'Segoe UI';font-size:14px;}}
    QWidget#sidebar {{background:#14243c;}} QWidget#sidebar QLabel {{background:transparent;color:#d9e7f7;}}
    QLabel#brand {{background:transparent;color:white;font-size:23px;font-weight:700;}}
    QLabel#subtitle {{background:transparent;color:#b6cce7;font-size:12px;}}
    QListWidget#nav {{background:#14243c;color:#e0eafa;border:0;outline:0;}}
    QListWidget#nav::item {{padding:13px 10px;margin:3px;border-radius:8px;}}
    QListWidget#nav::item:selected {{background:#2f65a7;color:white;}}
    QListWidget#nav::item:hover:!selected {{background:#203b5b;}}
    QLabel#heading {{font-size:26px;font-weight:700;color:{c['text']};}} QLabel#muted {{color:{c['muted']};}}
    QLabel#section {{font-size:15px;font-weight:600;}} QFrame#card {{background:{c['surface']};border:1px solid {c['line']};border-radius:12px;}}
    QFrame#card QLabel,QFrame#card QCheckBox {{background:transparent;}}
    QPushButton {{background:{c['accent']};color:white;border:0;border-radius:7px;padding:10px 14px;font-weight:600;}}
    QPushButton:hover {{background:{c['hover']};}} QPushButton:disabled {{background:#71839a;color:#ffffff;}}
    QPushButton#secondary {{background:{c['header']};color:{c['text']};}} QPushButton#secondary:hover {{background:{c['selected']};}}
    QPlainTextEdit,QLineEdit,QComboBox,QSpinBox,QTableWidget,QListWidget {{background:{c['field']};color:{c['text']};border:1px solid {c['line']};border-radius:6px;padding:5px;selection-background-color:{c['selected']};selection-color:{c['select_text']};}}
    QComboBox QAbstractItemView {{background:{c['surface']};color:{c['text']};selection-background-color:{c['selected']};selection-color:{c['select_text']};}}
    QTableWidget {{alternate-background-color:{c['alt']};gridline-color:{c['line']};padding:0;}}
    QTableWidget::item {{color:{c['text']};padding:5px;}} QTableWidget::item:selected {{background:{c['selected']};color:{c['select_text']};}}
    QHeaderView::section {{background:{c['header']};padding:8px;border:0;color:{c['text']};font-weight:600;}}
    QTableCornerButton::section {{background:{c['header']};border:0;}}
    QTabWidget::pane {{border:1px solid {c['line']};background:{c['surface']};}} QTabBar::tab {{background:{c['header']};color:{c['text']};padding:9px 14px;}} QTabBar::tab:selected {{background:{c['accent']};color:white;}}
    QProgressBar {{background:{c['alt']};border:0;border-radius:4px;min-height:8px;max-height:8px;}} QProgressBar::chunk {{background:{c['accent']};border-radius:4px;}}
    QProgressBar#unkBar::chunk {{background:#d78b43;}} QScrollArea {{border:0;}}
    """

def apply_theme(app,theme):
    c=THEMES[theme]; p=QPalette()
    for role,key in [('Window','bg'),('WindowText','text'),('Base','field'),('AlternateBase','alt'),('Text','text'),('Button','header'),('ButtonText','text'),('Highlight','selected'),('HighlightedText','select_text'),('ToolTipBase','surface'),('ToolTipText','text')]:
        p.setColor(getattr(QPalette.ColorRole,role),QColor(c[key]))
    app.setPalette(p);app.setStyleSheet(stylesheet(theme));app.setProperty('nmtTheme',theme)

class UnkHighlighter(QSyntaxHighlighter):
    def highlightBlock(self,line):
        import re
        fmt=QTextCharFormat();theme=QApplication.instance().property('nmtTheme') or 'Light';fmt.setForeground(QColor(THEMES[theme]['unk']));fmt.setFontWeight(QFont.Weight.Bold)
        for m in re.finditer(r'<unk>',line,re.I):self.setFormat(m.start(),m.end()-m.start(),fmt)

def highlight_editor(w):
    w.unk_highlighter=UnkHighlighter(w.document())

class WrapTable(QTableWidget):
    def resizeEvent(self,event):
        super().resizeEvent(event)
        if self.property('wrapRows'):self.resizeRowsToContents()

def wrap_columns(t, widths, stretches):
    t.setProperty('wrapRows',True);t.setWordWrap(True);h=t.horizontalHeader();h.setStretchLastSection(False)
    for j,width in widths.items():h.setSectionResizeMode(j,QHeaderView.ResizeMode.Interactive);t.setColumnWidth(j,width)
    for j in stretches:h.setSectionResizeMode(j,QHeaderView.ResizeMode.Stretch)
    t.verticalHeader().setDefaultSectionSize(34)
    t.resizeRowsToContents()

def info_line(x):
    return f"{x['latency_ms']:.1f} ms • {len(x['generated_ids'])} steps • OOV in {x['source_unk']} • UNK out {x['unk_tokens']} • EOS {'yes' if x['contains_eos'] else 'no'}"+(' • limit reached' if x['hit_limit'] else '')+(' • empty output' if x['empty_prediction'] else '')


def text(s='',object_name=None):
    w=QLabel(s); w.setWordWrap(True); w.setTextFormat(Qt.TextFormat.PlainText)
    if object_name: w.setObjectName(object_name)
    return w

def btn(s,fn,secondary=False):
    b=QPushButton(s); b.clicked.connect(fn)
    if secondary:b.setObjectName('secondary')
    return b

def editor(placeholder='',read_only=False):
    w=QPlainTextEdit();w.setPlaceholderText(placeholder);w.setReadOnly(read_only);w.setMinimumHeight(76);
    if read_only:highlight_editor(w)
    return w

def card():
    f=QFrame();f.setObjectName('card');l=QVBoxLayout(f);l.setContentsMargins(16,14,16,14);l.setSpacing(9);return f,l

def table(headers, rows):
    t=WrapTable(len(rows),len(headers));t.setHorizontalHeaderLabels(headers);t.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers);t.setAlternatingRowColors(True)
    for i,row in enumerate(rows):
        for j,v in enumerate(row):t.setItem(i,j,QTableWidgetItem(str(v)))
    t.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents);t.horizontalHeader().setStretchLastSection(True);return t

def csv_rows(name):
    with (RES/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

class Signals(QObject):
    result=Signal(object);error=Signal(str);finished=Signal()
class Job(QRunnable):
    def __init__(self,bundle,device,threads,names,source,steps,trace):
        super().__init__();self.signals=Signals();self.args=(bundle,device,threads,names,source,steps,trace)
    def run(self):
        try:
            from . import engine
            bundle,device,threads,names,source,steps,trace=self.args
            engine.initialize(bundle,device,threads)
            rows=[]
            for name in names:
                try:rows.append(engine.translate(name,source,steps,trace))
                except Exception as e:rows.append({'model':name,'error':str(e)})
            self.signals.result.emit(rows)
        except Exception as e:self.signals.error.emit(str(e))
        finally:self.signals.finished.emit()

class Studio(QMainWindow):
    def __init__(self):
        super().__init__();self.setWindowTitle('NMT Studio v2 • English → German');self.setWindowIcon(QIcon(str(ASSETS/'nmt_studio.ico')));self.resize(1260,820);self.setMinimumSize(940,650)
        self.settings=QSettings('NMTStudio','Desktop');self.pool=QThreadPool(self);self.pool.setMaxThreadCount(1);self.job=None;self.busy=False;self.actions=[]
        self.db=sqlite3.connect(DATA/'history.sqlite3');self.db.execute('CREATE TABLE IF NOT EXISTS history(id INTEGER PRIMARY KEY, created TEXT, model TEXT, source TEXT, translation TEXT, latency REAL, unk INTEGER)');self.db.commit()
        body=QWidget();self.setCentralWidget(body);outer=QHBoxLayout(body);outer.setContentsMargins(0,0,0,0);outer.setSpacing(0)
        side=QWidget();side.setObjectName('sidebar');side.setFixedWidth(218);sl=QVBoxLayout(side);sl.setContentsMargins(15,24,15,18);logo=QLabel();logo.setPixmap(QPixmap(str(ASSETS/'nmt_studio.png')).scaled(48,48,Qt.AspectRatioMode.KeepAspectRatio,Qt.TransformationMode.SmoothTransformation));sl.addWidget(logo);sl.addWidget(text('NMT Studio','brand'));sl.addWidget(text('ENGLISH → GERMAN\nIWSLT2017 • Offline','subtitle'));sl.addSpacing(24)
        self.nav=QListWidget();self.nav.setObjectName('nav');self.nav.addItems(['01  Translation','02  Compare Models','03  Evaluation','04  Decoding Analysis','05  History','06  Settings','07  About Project']);sl.addWidget(self.nav,1);sl.addWidget(text('LOCAL INFERENCE • V2\nNo cloud service required','subtitle'));outer.addWidget(side)
        main=QWidget();ml=QVBoxLayout(main);ml.setContentsMargins(25,18,25,12);self.stack=QStackedWidget();ml.addWidget(self.stack,1);self.status=text('Ready • Choose your model bundle in Settings.','muted');ml.addWidget(self.status);outer.addWidget(main,1)
        self.translation_page();self.compare_page();self.evaluation_page();self.decoding_page();self.history_page();self.settings_page();self.about_page();self.nav.currentRowChanged.connect(self.stack.setCurrentIndex);self.nav.setCurrentRow(0);self.refresh_history();self.update_bundle_status();self.change_theme(self.theme.currentText())
    def page(self,title,subtitle):
        w=QWidget();l=QVBoxLayout(w);l.setContentsMargins(0,0,0,0);l.setSpacing(12);l.addWidget(text(title,'heading'));l.addWidget(text(subtitle,'muted'));self.stack.addWidget(w);return l
    def translation_page(self):
        l=self.page('Translation','Translate a sentence using a locally trained English–German model.')
        f,c=card();c.addWidget(text('English input'));self.t_input=editor('Type an English sentence…');self.t_input.setPlainText('Good morning!');c.addWidget(self.t_input,1);self.t_count=text('','muted');c.addWidget(self.t_count);self.bind_count(self.t_input,self.t_count);line=QHBoxLayout();self.t_model=QComboBox();[self.t_model.addItem(LABELS[n],n) for n in NAMES];self.t_model.setCurrentIndex(2);line.addWidget(self.t_model,1);b=btn('Translate',lambda:self.start([self.t_model.currentData()],self.t_input.toPlainText(),False,'translation'));self.actions.append(b);line.addWidget(b);line.addWidget(btn('Clear',lambda:self.t_input.clear(),True));c.addLayout(line);l.addWidget(f,1)
        f,c=card();c.addWidget(text('German output'));self.t_output=editor('Translation appears here',True);c.addWidget(self.t_output,1);self.t_info=text('Greedy decoding • FP32','muted');c.addWidget(self.t_info);c.addWidget(btn('Copy translation',lambda:QApplication.clipboard().setText(self.t_output.toPlainText()),True));l.addWidget(f,1)
    def compare_page(self):
        l=self.page('Compare Models','Run the same source sentence through the selected models, sequentially to save RAM.');f,c=card();self.c_input=editor();self.c_input.setPlainText('The children are playing in the garden while their parents prepare dinner.');self.c_input.setMaximumHeight(115);c.addWidget(self.c_input);self.c_count=text('','muted');c.addWidget(self.c_count);self.bind_count(self.c_input,self.c_count);r=QHBoxLayout();self.checks={}
        for n in NAMES:
            a=QCheckBox(LABELS[n]);a.setChecked(True);self.checks[n]=a;r.addWidget(a)
        r.addWidget(btn('Clear',self.c_input.clear,True));c.addLayout(r);b=btn('Compare translations',lambda:self.start([n for n in NAMES if self.checks[n].isChecked()],self.c_input.toPlainText(),False,'compare'));self.actions.append(b);c.addWidget(b);l.addWidget(f)
        r=QHBoxLayout();self.c_outputs={};self.c_infos={}
        for n in NAMES:
            f,c=card();c.addWidget(text(LABELS[n],'section'));o=editor('Not run',True);c.addWidget(o,1);i=text('—','muted');c.addWidget(i);c.addWidget(btn('Copy',lambda o=o:QApplication.clipboard().setText(o.toPlainText()),True));self.c_outputs[n]=o;self.c_infos[n]=i;r.addWidget(f,1)
        l.addLayout(r,1)
        f,c=card();c.addWidget(text('Live comparison • relative bars, exact values shown','section'));g=QGridLayout();g.addWidget(text('Model'),0,0);g.addWidget(text('Latency (ms)'),0,1);g.addWidget(text('Output UNK'),0,2);self.live_bars={}
        for i,n in enumerate(NAMES,1):
            g.addWidget(text(LABELS[n]),i,0);parts=[]
            for j in (1,2):
                box=QWidget();box.setStyleSheet('background:transparent;');row=QHBoxLayout(box);row.setContentsMargins(0,0,0,0);bar=QProgressBar();bar.setRange(0,1000);bar.setValue(0);bar.setTextVisible(False);bar.setObjectName('unkBar' if j==2 else 'latencyBar');value=text('—','muted');value.setMinimumWidth(64);row.addWidget(bar,1);row.addWidget(value);g.addWidget(box,i,j);parts.append((bar,value))
            self.live_bars[n]=parts
        g.setColumnStretch(1,1);g.setColumnStretch(2,1);c.addLayout(g);l.addWidget(f)
    def update_bars(self,rows):
        valid={x['model']:x for x in rows if not x.get('error')};metrics=['latency_ms','unk_tokens']
        maxima=[max((float(x[k]) for x in valid.values()),default=0) for k in metrics]
        for n,parts in self.live_bars.items():
            for j,(bar,label) in enumerate(parts):
                x=valid.get(n);v=float(x[metrics[j]]) if x else 0
                bar.setValue(round(1000*v/maxima[j]) if maxima[j]>0 else 0);label.setText((f'{v:.1f}' if j==0 else str(int(v))) if x else '—')
    def bind_count(self,edit,label):
        def update():
            value=edit.toPlainText();label.setText(f'{len(value.split())} words • {len(value)} characters (before tokenization)')
        edit.textChanged.connect(update);update()
    def change_theme(self,theme):
        apply_theme(QApplication.instance(),theme)
        for w in self.findChildren(QPlainTextEdit):
            if hasattr(w,'unk_highlighter'):w.unk_highlighter.rehighlight()
        self.settings.setValue('theme',theme)
        self.color_trace_unk()
    def color_trace_unk(self):
        if not hasattr(self,'d_table'):return
        theme=QApplication.instance().property('nmtTheme') or 'Light'
        for i in range(self.d_table.rowCount()):
            item=self.d_table.item(i,1)
            if item and item.text().lower()=='<unk>':
                item.setForeground(QColor(THEMES[theme]['unk']));font=item.font();font.setBold(True);item.setFont(font)
    def evaluation_page(self):
        l=self.page('Evaluation Dashboard','Archived experimental results • Step 6 quality and Step 7 CPU latency are different protocols.');tabs=QTabWidget();l.addWidget(tabs,1)
        w=QWidget();v=QVBoxLayout(w);summary=csv_rows('step6_final_summary.csv');v.addWidget(table(['Model','BLEU (common)','chrF','Val loss','Parameters','B6 decoding'],[[LABELS[x['model']],f"{float(x['bleu']):.4f}",f"{float(x['chrf']):.4f}",f"{float(x['val_loss']):.4f}",x['params'],x['decoding']] for x in summary]));v.addWidget(text('8,079 test pairs; shared raw reference. LSTM uses Beam k=4; other models use greedy. Not a fully controlled decoding comparison.','muted'));tabs.addTab(w,'Quality')
        w=QWidget();v=QVBoxLayout(w);b=csv_rows('benchmark_summary.csv');v.addWidget(table(['Model','Device','Mean ms','Median ms','P95 ms','Sentences/s'],[[LABELS[x['model']],x['device'],*[f"{float(x[k]):.2f}" for k in ['mean_ms','median_ms','p95_ms','sentences_per_second']]] for x in b]));v.addWidget(text('Archived Step 7: CPU, 1 thread, batch 1, greedy, FP32, 8 sentences × 3 repeats. Does not include loading time.','muted'));tabs.addTab(w,'CPU benchmark')
        for name,title in [('train_loss.png','Training loss'),('validation_loss.png','Validation loss'),('bleu_by_length.png','BLEU by length'),('unk_sentence_rate_by_length.png','UNK by length'),('q2_scale_loss.png','Data scale')]:
            sc=QScrollArea();sc.setWidgetResizable(True);w=QWidget();v=QVBoxLayout(w);p=QLabel();pix=QPixmap(str(RES/name));p.setPixmap(pix.scaledToWidth(900,Qt.TransformationMode.SmoothTransformation));p.setAlignment(Qt.AlignmentFlag.AlignCenter);v.addWidget(p);sc.setWidget(w);tabs.addTab(sc,title)
    def decoding_page(self):
        l=self.page('Decoding Analysis','Inspect actual source and generated token IDs, EOS and top-5 probabilities.');f,c=card();self.d_input=editor();self.d_input.setPlainText('Sort of.');self.d_input.setMaximumHeight(105);c.addWidget(self.d_input);r=QHBoxLayout();self.d_model=QComboBox();[self.d_model.addItem(LABELS[n],n) for n in NAMES];self.d_model.setCurrentIndex(2);r.addWidget(self.d_model,1);b=btn('Trace decoding',lambda:self.start([self.d_model.currentData()],self.d_input.toPlainText(),True,'trace'));self.actions.append(b);r.addWidget(b);c.addLayout(r);l.addWidget(f);self.d_info=text('ID 617: archived Step 7 confirmed immediate EOS for Transformer.','muted');l.addWidget(self.d_info);self.d_tokens=editor('',True);self.d_tokens.setMaximumHeight(145);l.addWidget(self.d_tokens);self.d_table=table(['Step','Chosen token','ID','EOS probability','Top 5 tokens'],[]);wrap_columns(self.d_table,{0:58,1:125,2:64,3:115},[4]);l.addWidget(self.d_table,1)
    def history_page(self):
        l=self.page('Translation History','Stored locally in SQLite. No translation is sent to a server.');r=QHBoxLayout();r.addWidget(btn('Refresh',self.refresh_history,True));r.addWidget(btn('Export CSV',self.export_history,True));r.addWidget(btn('Clear history',self.clear_history,True));r.addStretch();l.addLayout(r);self.h_table=table(['Time (UTC)','Model','English','German','Latency ms','UNK'],[]);wrap_columns(self.h_table,{0:145,1:105,4:85,5:65},[2,3]);l.addWidget(self.h_table,1)
    def settings_page(self):
        l=self.page('Settings','Select the exported model bundle and runtime. CPU is recommended for the first test.');scroll=QScrollArea();scroll.setWidgetResizable(True);f,c=card();c.addWidget(text('Model bundle directory (contains manifest.json)'));r=QHBoxLayout();self.bundle=QLineEdit(self.bundle_path());r.addWidget(self.bundle,1);r.addWidget(btn('Browse',self.browse,True));c.addLayout(r);self.bundle_note=text('','muted');c.addWidget(self.bundle_note);c.addWidget(text('Appearance'));self.theme=QComboBox();self.theme.addItems(['Light','Dark']);self.theme.setCurrentText(self.settings.value('theme','Light') if self.settings.value('theme','Light') in THEMES else 'Light');self.theme.currentTextChanged.connect(self.change_theme);c.addWidget(self.theme);c.addWidget(text('Device'));self.device=QComboBox();self.device.addItems(['cpu','cuda']);self.device.setCurrentText(self.settings.value('device','cpu'));c.addWidget(self.device);c.addWidget(text('CPU threads'));self.threads=QSpinBox();self.threads.setRange(1,max(1,os.cpu_count() or 1));self.threads.setValue(int(self.settings.value('threads',1)));c.addWidget(self.threads);c.addWidget(text('Maximum generated steps (source limit: 255 tokens + EOS)'));self.steps=QSpinBox();self.steps.setRange(1,255);self.steps.setValue(int(self.settings.value('steps',60)));c.addWidget(self.steps);self.record=QCheckBox('Save successful translations locally');self.record.setChecked(self.settings.value('record',True,type=bool));c.addWidget(self.record);c.addWidget(btn('Save settings',self.save_settings));c.addStretch();scroll.setWidget(f);l.addWidget(scroll,1)
    def about_page(self):
        l=self.page('About Project','Neural Machine Translation • IWSLT2017 English → German');f,c=card();c.addWidget(text('206,112 Train · 888 Validation · 8,079 Test'));c.addWidget(text('Nhung: Seq2Seq LSTM | Khải: Bahdanau Attention | Đạt: Transformer Main | Quân: evaluation and deployment'));c.addWidget(text('Q1: Bahdanau improved BLEU over baseline across all sentence-length groups; the gain increased with length. Different parameter counts and decoding methods limit causal attribution.'));c.addWidget(text('Q2: Transformer Main had the lowest validation loss at 3K, 20K and 206K in the recorded experiments. These do not establish universal superiority; small-scale BLEU and controlled multi-seed runs are missing.'));c.addWidget(text('Limitations: fixed word-level vocabulary, UNK, possible name errors, repeated tokens, early EOS. This is an academic model, not a professional translator.'));c.addWidget(text('Runtime: PyTorch FP32, greedy decoding, Moses tokenizer/detokenizer, original model code and exported tensor-only weights.'));l.addWidget(f);l.addStretch()
    def bundle_path(self):
        local=HOME/'model_bundle';saved=Path(self.settings.value('bundle',str(local)))
        return str(saved if (saved/'manifest.json').is_file() else local)
    def browse(self):
        p=QFileDialog.getExistingDirectory(self,'Select model_bundle',self.bundle.text());
        if p:self.bundle.setText(p);self.update_bundle_status()
    def update_bundle_status(self):
        exists=(Path(self.bundle.text())/'manifest.json').is_file();self.bundle_note.setText('Manifest found; full checks run on first translation.' if exists else 'Missing manifest.json. Export and extract the model bundle first.');self.status.setText('Ready • Bundle manifest found.' if exists else 'Setup required • Select model_bundle in Settings.')
    def save_settings(self):
        for k,v in [('bundle',self.bundle.text()),('device',self.device.currentText()),('threads',self.threads.value()),('steps',self.steps.value()),('record',self.record.isChecked())]:self.settings.setValue(k,v)
        self.settings.sync();self.update_bundle_status()
    def start(self,names,source,trace,mode):
        if self.busy:return
        if not names or not source.strip():QMessageBox.warning(self,'Input','Select a model and enter an English sentence.');return
        if not (Path(self.bundle.text())/'manifest.json').is_file():QMessageBox.warning(self,'Model bundle missing','Run the export notebook and extract model_bundle. Then select it in Settings.');self.nav.setCurrentRow(5);return
        self.busy=True;self.mode=mode;self.status.setText('Running inference… First use includes model loading and checksum verification.');[a.setEnabled(False) for a in self.actions]
        if mode=='compare':
            self.update_bars([])
            for n in NAMES:self.c_outputs[n].clear();self.c_infos[n].setText('Running…' if n in names else 'Not selected')
        elif mode=='translation':self.t_output.clear();self.t_info.setText('Running…')
        else:self.d_tokens.clear();self.d_table.setRowCount(0);self.d_info.setText('Tracing…')
        self.job=Job(self.bundle.text(),self.device.currentText(),self.threads.value(),names,source,self.steps.value(),trace);self.job.signals.result.connect(self.on_results);self.job.signals.error.connect(self.on_error);self.job.signals.finished.connect(self.done);self.pool.start(self.job)
    def on_error(self,msg):
        self.status.setText('Inference failed: '+msg);QMessageBox.critical(self,'Inference failed',msg)
    def on_results(self,rows):
        ok=0
        for x in rows:
            n=x['model'];err=x.get('error');out='Error: '+err if err else x['translation_de'];info=err or info_line(x)
            if self.mode=='translation':self.t_output.setPlainText(out);self.t_info.setText(info)
            elif self.mode=='compare':self.c_outputs[n].setPlainText(out);self.c_infos[n].setText(info)
            else:
                self.d_info.setText(info)
                if not err:
                    self.d_tokens.setPlainText('Source: '+json.dumps(x['source_tokens'],ensure_ascii=False)+'\nSource IDs: '+str(x['source_ids'])+'\nOOV input: '+', '.join(t for t,i in zip(x['source_tokens'],x['source_ids']) if i==1)+'\nOutput: '+json.dumps(x['generated_tokens'],ensure_ascii=False)+'\nOutput IDs: '+str(x['generated_ids'])+'\nGerman: '+out)
                    self.d_table.setRowCount(len(x['trace']))
                    for i,s in enumerate(x['trace']):
                        for j,v in enumerate([s['step'],s['chosen_token'],s['chosen_id'],f"{s['eos_probability']:.2%}",'; '.join(f"{q['token']} ({q['probability']:.2%})" for q in s['top5'])]):self.d_table.setItem(i,j,QTableWidgetItem(str(v)))
                    self.d_table.resizeRowsToContents()
                    self.color_trace_unk()
            if not err:
                ok+=1
                if self.record.isChecked():self.db.execute('INSERT INTO history(created,model,source,translation,latency,unk) VALUES(?,?,?,?,?,?)',(datetime.now(timezone.utc).isoformat(timespec='seconds'),n,x['source_en'],out,x['latency_ms'],x['unk_tokens']))
        self.db.commit();self.refresh_history();
        if self.mode=='compare':self.update_bars(rows)
        self.status.setText(f'Completed {ok}/{len(rows)} • latency excludes model loading; trace includes probability extraction.')
    def done(self):self.busy=False;[a.setEnabled(True) for a in self.actions];self.job=None
    def history_rows(self):return self.db.execute('SELECT created,model,source,translation,latency,unk FROM history ORDER BY id DESC').fetchall()
    def refresh_history(self):
        rows=self.history_rows()[:500];self.h_table.setRowCount(len(rows))
        for i,row in enumerate(rows):
            for j,v in enumerate(row):self.h_table.setItem(i,j,QTableWidgetItem(f'{v:.2f}' if isinstance(v,float) else str(v)))
        self.h_table.resizeRowsToContents()
    def export_history(self):
        p,_=QFileDialog.getSaveFileName(self,'Export history','history.csv','CSV (*.csv)')
        if p:
            with open(p,'w',encoding='utf-8-sig',newline='') as f:w=csv.writer(f);w.writerow(['created','model','source','translation','latency_ms','unk']);w.writerows(self.history_rows())
    def clear_history(self):
        if QMessageBox.question(self,'Clear history','Delete all local translation history?')==QMessageBox.StandardButton.Yes:self.db.execute('DELETE FROM history');self.db.commit();self.refresh_history()
    def closeEvent(self,e):
        if self.busy:QMessageBox.information(self,'Inference running','Wait for the current translation to finish before closing.');e.ignore();return
        self.db.close();e.accept()

def main():
    app=QApplication(sys.argv);app.setStyle('Fusion');theme=QSettings('NMTStudio','Desktop').value('theme','Light');apply_theme(app,theme if theme in THEMES else 'Light');app.setWindowIcon(QIcon(str(ASSETS/'nmt_studio.ico')));w=Studio();w.show();return app.exec()
