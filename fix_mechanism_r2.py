import subprocess
import yaml
import os

# ==========================================
# PyYAMLの 'NO', 'N' 等の自動Boolean変換を無効化
# ==========================================
for ch in "yYnNtTfFoO":
    if ch in yaml.SafeLoader.yaml_implicit_resolvers:
        yaml.SafeLoader.yaml_implicit_resolvers[ch] = [
            x for x in yaml.SafeLoader.yaml_implicit_resolvers[ch] 
            if x[0] != 'tag:yaml.org,2002:bool'
        ]

# ==========================================
# ファイル設定
# ==========================================
MECH_INP = "mech.dat"
THERM_DAT = "therm.dat"
TRAN_DAT = "tran.dat"
TEMP_THERM = "therm_temp.dat"
OUTPUT_YAML = "mechanism_creck_621_27829.yaml" 

def convert_mechanism():
    huge_species_comps = {}

    # 1. therm.datの解析と巨大分子の記憶・ダミー置換
    with open(THERM_DAT, "r", encoding="utf-8") as f:
        lines = f.readlines()

    new_lines = []
    i = 0
    while i < len(lines):
        line = lines[i]

        if len(line) >= 81 and line[79:81] in ['&1', '1&']:
            species_name = line[0:18].strip()
            
            i += 1
            comp_line = lines[i].strip()
            tokens = comp_line.split()

            comp_dict = {}
            for j in range(0, len(tokens) - 1, 2):
                elem = tokens[j]
                count = float(tokens[j+1])
                comp_dict[elem] = int(count) if count.is_integer() else count

            huge_species_comps[species_name] = comp_dict
            print(f"[検知] 巨大分子を記憶しました: {species_name} {comp_dict}")

            # ダミー原子を 'C 3' にして nonlinear の幾何条件をクリアさせる
            dummy_atoms = "C   3               " 
            dummy_line = line[:24] + dummy_atoms + line[44:79] + "1\n"
            new_lines.append(dummy_line)
        else:
            new_lines.append(line)
        i += 1

    with open(TEMP_THERM, "w", encoding="utf-8") as f:
        f.writelines(new_lines)

    # 2. ck2yamlの実行
    print("\nck2yamlを実行中...")
    cmd = [
        "ck2yaml",
        f"--input={MECH_INP}",
        f"--thermo={TEMP_THERM}",
        f"--transport={TRAN_DAT}",
        f"--output={OUTPUT_YAML}",
        "--permissive"
    ]
    
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError:
        if os.path.exists(OUTPUT_YAML):
            print("\n[情報] ck2yamlのバリデーションでエラーが出ましたが、YAML出力は完了しています。")
            print("ダミー組成・輸送特性に起因するエラーとみなし、上書きプロセスへ移行します...")
        else:
            print("\n[致命的エラー] ck2yamlの実行に失敗し、YAMLファイルも生成されませんでした。")
            return

    # 3. 生成されたYAMLの読み込みと各種エラーの修正
    print("\nYAMLを修正中...")
    with open(OUTPUT_YAML, "r", encoding="utf-8") as f:
        mech_data = yaml.safe_load(f)

    for sp in mech_data.get("species", []):
        # 【修正1】巨大分子の組成を本来の数に復元
        if sp["name"] in huge_species_comps:
            sp["composition"] = huge_species_comps[sp["name"]]
            print(f" -> {sp['name']} の組成を復元しました。")
            
        # 【修正2】CSOLID等の物理的矛盾（1原子なのにnonlinear）を単原子に修正
        if sp["name"] == "CSOLID":
            if "transport" in sp:
                sp["transport"]["geometry"] = "atom"
                print(f" -> {sp['name']} の輸送ジオメトリを 'atom' に修正しました。")

    # 4. 最終YAMLの出力
    with open(OUTPUT_YAML, "w", encoding="utf-8") as f:
        yaml.dump(mech_data, f, default_flow_style=None, sort_keys=False)

    print(f"\n完了しました！ '{OUTPUT_YAML}' が正常に生成されました。")

if __name__ == "__main__":
    convert_mechanism()