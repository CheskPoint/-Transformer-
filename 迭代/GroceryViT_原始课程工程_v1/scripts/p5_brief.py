"""Compact extract of archived summaries, percentage metrics in percentage points."""
import pandas as pd
from scripts.p5_lock import ROOT


def extract(name, condition, columns, multiplier=100):
    df = pd.read_csv(ROOT/(name+'.csv')).query(condition)
    keys = [k for k in ['model','seed','level','stage','strategy','threshold'] if k in df]
    print(name)
    print((df.set_index(keys)[columns.split()]*multiplier).round(4).to_string())


if __name__=='__main__':
    raw = "split=='test' and stage=='raw'"
    primary = "split=='test' and model in ['M4','M5']"
    extract('classification_summary',raw,'accuracy_mean accuracy_std macro_f1_mean macro_f1_std')
    extract('classification_paired',raw,'accuracy macro_f1')
    extract('classification_paired_summary',raw,'accuracy_mean accuracy_std macro_f1_mean macro_f1_std')
    extract('strategies_summary',primary,'fine_rate_mean coarse_rate_mean reject_rate_mean coverage_mean coverage_std fine_acc_mean coarse_acc_mean error_rate_mean risk_mean risk_std')
    extract('strategies_paired',"split=='test' and strategy=='S4'",'coverage error_rate risk')
    extract('calibration_summary',primary,'ece_mean nll_mean brier_mean',1)
    extract('curves_summary',primary+" and curve=='fixed_fine' and threshold==0.7 and strategy in ['S2','S3','S4']",'coverage_mean risk_mean')
    extract('strategies',primary+" and strategy=='S4'",'n_f n_c n_reject correct_f correct_c fine_acc coarse_acc',1)
    d = pd.read_csv(ROOT/'strategies.csv').query("split=='test' and strategy=='S4'")
    print('S4 test target count',len(d.query('fine_acc>=.95 and coarse_acc>=.95 and n_f>=30 and n_c>=30')))
