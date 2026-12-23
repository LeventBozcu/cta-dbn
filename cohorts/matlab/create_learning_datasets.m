clc;
clear all;

%% Load datasets
dataset1 = readtable("mimic_iii_carevue_dataset_table_imputed.csv");  % MIMIC-III CareVue
dataset2 = readtable("mimic_iv_dataset_table.csv");                   % MIMIC-IV

%% --- Sanity checks on required columns ---
reqCols = {'bloc','icustayid'};
for k = 1:numel(reqCols)
    if ~ismember(reqCols{k}, dataset1.Properties.VariableNames)
        error('MIMIC-III CareVue table is missing required column: %s', reqCols{k});
    end
    if ~ismember(reqCols{k}, dataset2.Properties.VariableNames)
        error('MIMIC-IV table is missing required column: %s', reqCols{k});
    end
end

%% =================== MIMIC-III CareVue: crop bloc 2..20 and shift to 1..19 ===================
fprintf('Processing MIMIC-III CareVue (mimic_iii_carevue_dataset_table_imputed.csv)...\n');

ids1 = unique(dataset1.icustayid);
mimic3_carevue_cropped = dataset1([],:);

for i = 1:numel(ids1)
    this_id = ids1(i);
    idx = (dataset1.icustayid == this_id);
    sub = dataset1(idx, :);
    keep = (sub.bloc >= 2) & (sub.bloc <= 20);
    sub = sub(keep, :);

    if isempty(sub)
        continue;
    end

    sub = sortrows(sub, 'bloc');
    sub.bloc = sub.bloc - 1;
    mimic3_carevue_cropped = [mimic3_carevue_cropped; sub]; %#ok<AGROW>
end

fprintf('MIMIC-III CareVue: resulting bloc min = %d, max = %d\n', ...
        min(mimic3_carevue_cropped.bloc), max(mimic3_carevue_cropped.bloc));

%% =================== MIMIC-IV: crop bloc 1..19 (no shift) ===================
fprintf('Processing MIMIC-IV (mimic_iv_dataset_table.csv)...\n');

ids2 = unique(dataset2.icustayid);
mimic4_cropped = dataset2([],:);

for i = 1:numel(ids2)
    this_id = ids2(i);
    idx = (dataset2.icustayid == this_id);
    sub = dataset2(idx, :);
    keep = (sub.bloc >= 1) & (sub.bloc <= 19);
    sub = sub(keep, :);

    if isempty(sub)
        continue;
    end

    sub = sortrows(sub, 'bloc');

    if sub.bloc(1) ~= 1
        warning('MIMIC-IV: icustayid %d has first bloc = %d (expected 1).', ...
                this_id, sub.bloc(1));
    end

    mimic4_cropped = [mimic4_cropped; sub]; %#ok<AGROW>
end

fprintf('MIMIC-IV: resulting bloc min = %d, max = %d\n', ...
        min(mimic4_cropped.bloc), max(mimic4_cropped.bloc));

%% =================== Save outputs ===================

writetable(mimic3_carevue_cropped, "mimic_iii_carevue_dataset.csv");
writetable(mimic4_cropped, "mimic_iv_dataset.csv");

fprintf('Saved:\n  - mimic_iii_carevue_dataset.csv\n  - mimic_iv_dataset.csv\n');
