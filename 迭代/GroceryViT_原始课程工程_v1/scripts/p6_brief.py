"""Extract observations without tuning the locked protocol."""
import pandas as pd
from scripts.p6_metrics import OUT,KINDS


def brief():
    def table(name):
        return pd.read_csv(OUT/(name+'.csv'))
    def show(d,k,scale=100):
        print(k)
        print((d.pivot(index='model',columns='condition',values=k)[KINDS]*scale).round(3).to_string())
    classification = table('classification_summary')
    for level in ['fine','coarse']:
        d = classification[classification.level==level]
        print(level)
        show(d,'accuracy_mean')
        show(d,'accuracy_drop_pp_mean',1)
        show(d,'macro_f1_mean')
        print('Most frequent directed confusions, summed over seeds')
        top = table('top10')
        print(top[(top.model.isin(['M1','M4','M5']))&(top.level==level)].groupby(
            ['model','condition']).head(1).to_string(index=False))
    strategy = table('strategies_summary').query("strategy=='S4'")
    for k in ['coverage','error_rate','risk','correct_rate','fine_rate','coarse_rate','consistency']:
        show(strategy,k+'_mean')
    change = table('transitions_summary')
    for k in ['fine_lost','lost_rescued','lost_rejected','lost_wrong_output','avoided']:
        show(change,k+'_mean',1)
    print('M4 - M5 (percentage points)')
    print((table('classification_paired_summary').set_index(['level','condition'])[
        ['accuracy_mean','accuracy_std','macro_f1_mean','macro_f1_std']]*100).round(3).to_string())
    per = table('classes_summary').query("level=='fine' and model=='M4' and condition!='Clean'")
    print(per.sort_values('recall_drop_pp_mean',ascending=False).groupby('condition').head(1)[
        ['condition','name','support_mean','recall_mean','recall_drop_pp_mean']].to_string(index=False))
    speed = table('speed/summary').set_index('model')
    print(speed[['total_mean','trainable_mean','frozen_mean','weight_bytes_mean','train_s_sum','preprocess_ms_median_mean',
        'forward_ms_median_mean','forward_ms_p95_mean','decision_ms_median_mean','post_ms_median_mean',
        'total_ms_median_mean','total_ms_p95_mean','peak_wset_mib_mean']].round(5).to_string())


if __name__=='__main__':
    brief()
