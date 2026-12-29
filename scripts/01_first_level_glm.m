% First-level GLMs, three-epoch model (encoding / delay / probe), one model per run.
% 21 columns: 6 delay_{condition}_{category}, 2 encoding_{category}, 6 probe_{condition}_{category},
% 6 motion parameters, constant. TR 1.825 s, microtime resolution 48 / onset 1, canonical HRF,
% 128 s high-pass filter, AR(1); unsmoothed, slice-time-corrected and realigned images (rar*).
clearvars;

% ===================== CONFIGURATION =====================
% All paths and the sample come from config.yaml in the repository root (the one file to edit).
% Run from the repository folder:  >> run scripts/01_first_level_glm.m
addpath(fileparts(mfilename('fullpath')));        % for read_config.m
cfg = read_config();
designMatrixDirectory = cfg.paths.onsets_dir;     % S<subj>/S<subj>_run<run>_threeEpoch_designMatrix.csv
dataRoot  = cfg.paths.data_root;                  % sub-XX/<func_folder>/ with rarsub-XX_bold_runN.nii and rp_*.txt
funcFolder = cfg.func_folder;
subjects  = reshape(cellfun(@(x) sscanf(x, 'sub-%d'), cfg.subjects), 1, []);   % final sample (N = 22), as a row
outPrefix = cfg.model_folder_prefix;              % model folders: <outPrefix><run>
for p = {designMatrixDirectory, dataRoot}
    if startsWith(p{1}, '/path/to'), error('Set the paths in config.yaml (still %s)', p{1}); end
    if ~isfolder(p{1}), error('Folder from config.yaml not found: %s', p{1}); end
end
nExpectedConds = 14;
% =========================================================

spm('Defaults', 'fMRI');
spm_jobman('initcfg');

for s = subjects
    dataDirectory = fullfile(dataRoot, sprintf('sub-%02d', s), funcFolder);
    fmriRuns = dir(fullfile(dataDirectory, 'rarsub-*_bold_run*.nii'));
    fprintf('\n=== sub-%02d: %d runs found ===\n', s, numel(fmriRuns));

    for iRun = 1:numel(fmriRuns)
        filename = fmriRuns(iRun).name;
        tokens = regexp(filename, 'rarsub-(\d+)_bold_run(\d+)\.nii', 'tokens');
        if isempty(tokens), continue; end
        subjectID = tokens{1}{1};
        run = str2double(tokens{1}{2});           % run number from the FILE NAME, not the loop index

        designMatrixFile    = fullfile(designMatrixDirectory, sprintf('S%d', str2double(subjectID)), ...
                                       sprintf('S%d_run%d_threeEpoch_designMatrix.csv', str2double(subjectID), run));
        motionRegressorFile = fullfile(dataDirectory, sprintf('rp_sub-%s_bold_run%d.txt', subjectID, run));
        if ~isfile(designMatrixFile),    error('Missing design matrix: %s', designMatrixFile); end
        if ~isfile(motionRegressorFile), error('Missing motion file: %s', motionRegressorFile); end

        spm_mat_dir = fullfile(dataDirectory, sprintf('%s%d', outPrefix, run));
        if ~exist(spm_mat_dir, 'dir'), mkdir(spm_mat_dir); end

        T = readtable(designMatrixFile, 'TextType', 'string');
        conds = unique(T.condition, 'stable');    % keep the file's order: 6 delay, 2 encoding, 6 probe
        if numel(conds) ~= nExpectedConds
            error('%s: %d conditions (expected %d)', designMatrixFile, numel(conds), nExpectedConds);
        end

        matlabbatch = {};
        matlabbatch{1}.spm.stats.fmri_spec.dir = {spm_mat_dir};
        matlabbatch{1}.spm.stats.fmri_spec.timing.units   = 'secs';
        matlabbatch{1}.spm.stats.fmri_spec.timing.RT      = 1.825;
        matlabbatch{1}.spm.stats.fmri_spec.timing.fmri_t  = 48;    % microtime resolution
        matlabbatch{1}.spm.stats.fmri_spec.timing.fmri_t0 = 1;     % = slice-timing reference (24 ms): first of 48 microtime bins (38 ms each)
        matlabbatch{1}.spm.stats.fmri_spec.sess.scans = {fullfile(dataDirectory, filename)};
        for c = 1:numel(conds)
            rows = T.condition == conds(c);
            matlabbatch{1}.spm.stats.fmri_spec.sess.cond(c).name     = char(conds(c));
            matlabbatch{1}.spm.stats.fmri_spec.sess.cond(c).onset    = T.onset(rows);
            matlabbatch{1}.spm.stats.fmri_spec.sess.cond(c).duration = T.duration(rows);
            matlabbatch{1}.spm.stats.fmri_spec.sess.cond(c).tmod     = 0;
            matlabbatch{1}.spm.stats.fmri_spec.sess.cond(c).pmod     = struct('name', {}, 'param', {}, 'poly', {});
            matlabbatch{1}.spm.stats.fmri_spec.sess.cond(c).orth     = 1;
        end
        matlabbatch{1}.spm.stats.fmri_spec.sess.multi     = {''};
        matlabbatch{1}.spm.stats.fmri_spec.sess.regress   = struct('name', {}, 'val', {});
        matlabbatch{1}.spm.stats.fmri_spec.sess.multi_reg = {motionRegressorFile};
        matlabbatch{1}.spm.stats.fmri_spec.sess.hpf       = 128;
        % explicit defaults, for reproducibility
        matlabbatch{1}.spm.stats.fmri_spec.bases.hrf.derivs = [0 0];
        matlabbatch{1}.spm.stats.fmri_spec.volt    = 1;
        matlabbatch{1}.spm.stats.fmri_spec.global  = 'None';
        matlabbatch{1}.spm.stats.fmri_spec.mthresh = 0.8;
        matlabbatch{1}.spm.stats.fmri_spec.mask    = {''};
        matlabbatch{1}.spm.stats.fmri_spec.cvi     = 'AR(1)';

        matlabbatch{2}.spm.stats.fmri_est.spmmat = {fullfile(spm_mat_dir, 'SPM.mat')};
        matlabbatch{2}.spm.stats.fmri_est.write_residuals = 0;
        matlabbatch{2}.spm.stats.fmri_est.method.Classical = 1;

        spm_jobman('run', matlabbatch);

        % check: 14 conditions + 6 motion + constant, delay betas first
        load(fullfile(spm_mat_dir, 'SPM.mat'), 'SPM');
        fprintf('  run %d: %d scans, %d columns; betas 1-6 = %s\n', run, SPM.nscan, numel(SPM.xX.name), ...
                strjoin(SPM.xX.name(1:6), ' | '));
        if numel(SPM.xX.name) ~= 21, warning('  run %d: expected 21 columns', run); end
    end
end
disp('Three-epoch GLMs completed.');
