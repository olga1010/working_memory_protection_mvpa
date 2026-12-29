% Remove computer-specific absolute paths (which include your user name) from the SPM.mat files in the
% OpenNeuro derivatives folder written by build_openneuro_derivatives.py.
%
%   SPM.swd                     -> '.'
%   SPM.xY.P, SPM.xY.VY.fname   -> file name only (e.g. rarsub-02_bold_run1.nii)
%   SPM.xY.VY.private           -> removed (it holds a second copy of the full path)
%   SPM.xM.VM / SPM.VM fname    -> file name only
%
% The design, betas and regressor names (SPM.xX.name, SPM.Vbeta) are unchanged. Files are saved uncompressed
% (-v6) so the final check below can search them. Works on the COPIES in derivatives/ only: never point it at
% your working models. Run in MATLAB with SPM12 on the path.

% Paths come from config.yaml in the repository root.
addpath(fullfile(fileparts(fileparts(mfilename('fullpath'))), 'scripts'));   % for read_config.m
cfg = read_config();
derivRoot = fullfile(cfg.paths.openneuro_dataset, 'derivatives', 'three_epoch_glm');
privateStrings = cellstr(cfg.openneuro.private_strings);   % anything that must not appear in the shared files
if startsWith(cfg.paths.openneuro_dataset, '/path/to'), error('Set paths.openneuro_dataset in config.yaml'); end

files = dir(fullfile(derivRoot, 'sub-*', 'func', 'run-*', 'SPM.mat'));
if isempty(files), error('No SPM.mat files under %s', derivRoot); end

for k = 1:numel(files)
    f = fullfile(files(k).folder, files(k).name);
    S = load(f, 'SPM'); SPM = S.SPM;
    SPM.swd = '.';
    if isfield(SPM, 'xY')
        if isfield(SPM.xY, 'P')
            P = cellstr(SPM.xY.P);
            for i = 1:numel(P), [~, n, e] = fileparts(P{i}); P{i} = [n e]; end
            SPM.xY.P = char(P);
        end
        if isfield(SPM.xY, 'VY')
            for i = 1:numel(SPM.xY.VY)
                [~, n, e] = fileparts(SPM.xY.VY(i).fname); SPM.xY.VY(i).fname = [n e];
            end
            if isfield(SPM.xY.VY, 'private'), SPM.xY.VY = rmfield(SPM.xY.VY, 'private'); end
        end
    end
    if isfield(SPM, 'xM') && isfield(SPM.xM, 'VM') && isfield(SPM.xM.VM, 'fname')
        [~, n, e] = fileparts(SPM.xM.VM.fname); SPM.xM.VM.fname = [n e];
        if isfield(SPM.xM.VM, 'private'), SPM.xM.VM = rmfield(SPM.xM.VM, 'private'); end
    end
    if isfield(SPM, 'VM') && isfield(SPM.VM, 'fname')
        [~, n, e] = fileparts(SPM.VM.fname); SPM.VM.fname = [n e];
        if isfield(SPM.VM, 'private'), SPM.VM = rmfield(SPM.VM, 'private'); end
    end
    save(f, 'SPM', '-v6');
end

% Check every scrubbed file for the private strings
bad = {};
for k = 1:numel(files)
    f = fullfile(files(k).folder, files(k).name);
    txt = fileread(f);
    for s = privateStrings
        if contains(txt, s{1}), bad{end+1} = sprintf('%s  (contains "%s")', f, s{1}); end %#ok<SAGROW>
    end
end
if isempty(bad)
    fprintf('Done: %d SPM.mat files scrubbed; none contains %s.\n', numel(files), strjoin(privateStrings, ', '));
else
    fprintf(2, 'Still found in:\n  %s\nFind the field with:  S = load(f); disp(S.SPM)\n', strjoin(bad, '\n  '));
end
