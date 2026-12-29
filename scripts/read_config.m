function cfg = read_config(configFile)
% READ_CONFIG  Read config.yaml for the MATLAB scripts (01_first_level_glm.m, tools/scrub_spm_mat_paths.m).
%
%   cfg = read_config()            % config.yaml in the repository root (or the file in MVPA_CONFIG)
%   cfg = read_config(configFile)
%
% Understands the simple format of config.example.yaml only: "key: value", one level of indentation,
% lists in [ ], {} for an empty mapping, # comments. Values become text, numbers or cell arrays of text.

if nargin < 1 || isempty(configFile)
    configFile = getenv('MVPA_CONFIG');
    if isempty(configFile)
        configFile = fullfile(fileparts(fileparts(mfilename('fullpath'))), 'config.yaml');
    end
end
if ~isfile(configFile)
    error('Config file not found: %s\nCopy config.example.yaml to config.yaml and fill in your paths.', configFile);
end

lines = regexp(fileread(configFile), '\r?\n', 'split');
cfg = struct();
section = '';
for i = 1:numel(lines)
    raw = regexprep(lines{i}, '\s+#.*$|^\s*#.*$', '');          % drop comments
    if isempty(strtrim(raw)), continue; end
    indent = numel(regexp(raw, '^\s*', 'match', 'once'));
    tok = regexp(strtrim(raw), '^(?<key>[^:\s][^:]*?):(?<value>\s.*)?$', 'names', 'once');
    if isempty(tok) || ~isfield(tok, 'key') || isempty(tok.key)
        error('%s, line %d: expected "key: value", found: %s', configFile, i, strtrim(lines{i}));
    end
    key = matlab.lang.makeValidName(strtrim(tok.key));
    value = '';
    if isfield(tok, 'value'), value = strtrim(tok.value); end
    if indent == 0
        if isempty(value)                                     % "paths:" starts a section
            section = key;
            cfg.(key) = struct();
        else
            section = '';
            cfg.(key) = parse_value(value);
        end
    elseif ~isempty(section)
        cfg.(section).(key) = parse_value(value);
    else
        error('%s, line %d: indented line outside a section', configFile, i);
    end
end
end


function v = parse_value(s)
s = strtrim(s);
if isempty(s)
    v = '';
elseif strcmp(s, '{}')
    v = struct();
elseif s(1) == '[' && s(end) == ']'
    inner = strtrim(s(2:end-1));
    if isempty(inner)
        v = {};
    else
        v = cellfun(@unquote, strtrim(strsplit(inner, ',')), 'UniformOutput', false);
    end
elseif s(1) == '{' && s(end) == '}'
    v = struct();
    for p = strtrim(strsplit(s(2:end-1), ','))
        kv = regexp(p{1}, '^(?<k>[^:]+):(?<v>.*)$', 'names', 'once');
        v.(matlab.lang.makeValidName(strtrim(kv.k))) = parse_value(kv.v);
    end
elseif ~isnan(str2double(s)) && isempty(regexp(s, '[^0-9eE.+-]', 'once'))
    v = str2double(s);
else
    v = unquote(s);
end
end


function s = unquote(s)
s = strtrim(s);
if numel(s) >= 2 && any(s(1) == '"''') && s(end) == s(1)
    s = s(2:end-1);
end
end
