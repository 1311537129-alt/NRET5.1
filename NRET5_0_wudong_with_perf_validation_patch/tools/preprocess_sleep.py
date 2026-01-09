import os
import glob
import numpy as np
import mne

# ================= 配置区域 =================
# 请确保路径正确
RAW_DATA_DIR = os.path.join("data", "sleep_edf_raw")
OUTPUT_PATH = os.path.join("data", "sleep_edf.npz")

TARGET_SFREQ = 100
EPOCH_SEC = 30

# 标签映射
STAGE_MAPPING = {
    'Sleep stage W': 0,
    'Sleep stage 1': 1,
    'Sleep stage 2': 2,
    'Sleep stage 3': 3,
    'Sleep stage 4': 3,
    'Sleep stage R': 4,
}
# ===========================================

def find_hypnogram(psg_path):
    """
    智能寻找对应的 Hypnogram 文件。
    因为 Sleep-EDF 的命名规则可能是:
    PSG: SC4001E0-PSG.edf -> Hypno: SC4001EC-Hypnogram.edf
    (E0 和 EC 不匹配，直接 replace 会失败)
    """
    folder = os.path.dirname(psg_path)
    filename = os.path.basename(psg_path)
    
    # 提取受试者 ID (例如 "SC4001")
    subject_id = filename[:6] 
    
    # 在同目录下找该受试者的 Hypnogram 文件
    search_pattern = os.path.join(folder, f"{subject_id}*Hypnogram.edf")
    candidates = glob.glob(search_pattern)
    
    if len(candidates) > 0:
        return candidates[0] # 返回找到的第一个匹配项
    return None

def preprocess():
    psg_fnames = glob.glob(os.path.join(RAW_DATA_DIR, "*PSG.edf"))
    psg_fnames.sort()
    
    if len(psg_fnames) == 0:
        print(f"❌ 错误: 在 {RAW_DATA_DIR} 下没找到任何 *PSG.edf 文件！")
        return

    print(f"✅ 找到 {len(psg_fnames)} 个 PSG 文件，准备处理...")

    all_signals = []
    all_labels = []
    
    count = 0
    for psg_path in psg_fnames:
        # 使用智能匹配查找标签文件
        hyp_path = find_hypnogram(psg_path)
        
        if hyp_path is None or not os.path.exists(hyp_path):
            # 只有真的找不到才报错
            print(f"⚠️ 跳过: 找不到对应标签 (搜寻 ID: {os.path.basename(psg_path)[:6]})")
            continue
            
        print(f"正在处理: {os.path.basename(psg_path)}")
        print(f"   └-> 对应标签: {os.path.basename(hyp_path)}")

        try:
            raw = mne.io.read_raw_edf(psg_path, preload=True, verbose=False)
            annot = mne.read_annotations(hyp_path)
            raw.set_annotations(annot, emit_warning=False)

            target_ch = [ch for ch in raw.ch_names if "Fpz-Cz" in ch]
            if not target_ch:
                print("   -> 没找到 Fpz-Cz 通道，跳过")
                continue
            
            raw.pick_channels(target_ch)
            raw.filter(0.3, 35., verbose=False)
            
            if raw.info['sfreq'] != TARGET_SFREQ:
                raw.resample(TARGET_SFREQ, verbose=False)

            events, event_id = mne.events_from_annotations(
                raw, event_id=STAGE_MAPPING, chunk_duration=EPOCH_SEC, verbose=False
            )

            tmax = 30. - 1. / raw.info['sfreq']
            epochs = mne.Epochs(
                raw, events, event_id=event_id,
                tmin=0, tmax=tmax,
                baseline=None, verbose=False
            )

            data = epochs.get_data()
            if len(data) == 0:
                print("   -> ⚠️ 数据为空，跳过")
                continue

            data = data.squeeze(1) 
            labels = events[:, 2]

            all_signals.append(data)
            all_labels.append(labels)
            count += 1
            print(f"   -> 成功提取 {len(labels)} 个片段")

        except Exception as e:
            print(f"   ❌ 处理出错: {e}")

    if len(all_signals) > 0:
        final_signals = np.concatenate(all_signals, axis=0).astype(np.float32)
        final_labels = np.concatenate(all_labels, axis=0).astype(np.longlong)
        
        print("\n" + "="*30)
        print(f"🎉 处理完成！共处理 {count} 个文件")
        print(f"最终信号形状: {final_signals.shape}")
        print(f"最终标签形状: {final_labels.shape}")
        
        np.savez(OUTPUT_PATH, signals=final_signals, labels=final_labels)
        print(f"文件已保存至: {OUTPUT_PATH}")
    else:
        print("❌ 未提取到任何数据，请检查是否缺少 Hypnogram 文件。")

if __name__ == "__main__":
    preprocess()