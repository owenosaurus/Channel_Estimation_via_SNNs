clear; clc;

% Run this file to generate the five dataset folders used by the trainers.
% The benchmark and Stage 2 share the same simulated bursts and labels.
% Completed folders are swapped into place only after all splits succeed.
% Older datasets are moved to dataset_backups/ under the output root.
cfg.generatorVersion = 'GENDATA_PAIRED_BENCHMARK';
cfg.stage = 2;
sourcePath = mfilename('fullpath');
assert(~isempty(sourcePath), ...
    'Save this complete script as gendata.m and run the saved file.');
rootDir = fileparts(sourcePath);
fprintf('Running file: %s.m\n', sourcePath);

cfg.seed = 17;
cfg.labelMode = 'channel';
cfg.generateTrainValTest = true;
cfg.generateBER = true;
cfg.includeLLTF = false;       % X128: received DATA, with separate L-LTF files
cfg.saveMeta = true;           % channel and SNR for each shuffled row
cfg.modulationOrder = 64;       % this generator is specifically for 64-QAM
cfg.numDataSymbols = 1;         % keep 1 for exactly 104 target columns
cfg.selfTestOnly = false;     % true: run algebraic checks, write no dataset
cfg.smokeTest = false;        % true: 2 rows/condition under smoke/ only

cfg.channelBandwidth = 'CBW20';
cfg.sampleRate = 20e6;
cfg.carrierFrequency = 5.25e9;
cfg.environmentalSpeedKmh = 0.62;
cfg.tailZeros = 128;
cfg.headZeros = 64;
cfg.maxSyncOffset = 48;
cfg.channels = ["Model-A","Model-B","Model-C", "Model-D","Model-E","Model-F"];
cfg.channelKeys = ["tgn_a","tgn_b","tgn_c","tgn_d","tgn_e","tgn_f"];
cfg.snr = -9:3:18;              % COMMON train/val/test grid; mixed within each split
cfg.trainPerCondition = 3500;
cfg.valPerCondition = 1500;
cfg.testPerCondition = 1500;
cfg.snrBER = cfg.snr;
cfg.berPerCondition = 1500;
cfg.berSeedOffset = 6000000;

%% Stage 2 and benchmark controls
% B: decay/tau is varied in PYTHON. Reuse the same dataset for every tau.
cfg.saveLLTFSidecar = true;       % *_lltf.csv: 256 real coordinates, same rows as X
cfg.saveNominalChannel = true;   % *_h_nominal.csv: clean, nominal-timing reference
% 'window': clean H(k)*exp(+j*2*pi*k*STO/N), recommended for equalization.
% 'nominal': original clean H(k); measuring joint timing-invariant recovery.
% Neither target includes CFO, AWGN, or symbols from a misaligned L-LTF.
cfg.channelTarget = 'window';

% Train/validation offsets are drawn independently for every dataset ROW.
% Each row is one burst: CFO and TO remain constant throughout that burst.
% 'gaussian': CFO = sigmaCFO*Z1, TO = round(sigmaTO*Z2), Z1,Z2 ~ N(0,1).
% The means are FIXED at zero. Standard deviations below are experiment choices.
cfg.trainImpairmentMode = 'gaussian'; % 'none', 'uniform', or 'gaussian'
cfg.trainCFONormStd = 0.01;
cfg.trainTimingStdSamples = 1.0;
% No clipping or rejection sampling is applied in Gaussian mode.
% The following ranges are used ONLY by 'uniform'; they do NOT cap Gaussian draws.
cfg.trainCFONormRange = [-0.10 0.10];
cfg.trainTimingRange = [-4 4];
% Preserve the original zero-offset test control by default.
% Set to 'same_as_train' for an independent Gaussian-distributed test split too.
cfg.testImpairmentMode = 'none';      % 'none' or 'same_as_train'
% A resource guard, not a distribution cutoff: oversized buffers cause an error.
cfg.maxBufferedSamples = 1000000;

% C: independent one-factor sweeps. Zero-offset control is the BER root.
cfg.generateRobustness = true;       % requires cfg.generateBER=true
cfg.cfoNormGrid = [-0.02, -0.01 -0.005 -0.002 0 0.002 0.005 0.01 0.02];
cfg.timingOffsetGrid = [-4 -2 -1 0 1 2 4];
cfg.robustPerCondition = 300;         % <= berPerCondition for exact row pairing
% Optional joint grid; default off to avoid a large Cartesian product.
cfg.generateJoint = false;
cfg.jointCFONormGrid = [-0.10 0 0.10];
cfg.jointTimingOffsetGrid = [-4 0 4];
% Each condition draws augmentation offsets from a separate local RNG.
cfg.impairmentSeedOffset = 1900000000;
cfg.currentScenario = struct('name','clean','mode','none', ...
    'cfoNorm',0,'timingSamples',0);


required = {'wlanTGnChannel','wlanNonHTConfig','wlanNonHTOFDMInfo', ...
    'wlanLLTF','wlanLLTFDemodulate','wlanLLTFChannelEstimate', ...
    'wlanConstellationMap','ofdmmod','ofdmdemod'};
for k = 1:numel(required)
    assert(exist(required{k}, 'file') ~= 0 || ...
        exist(required{k}, 'class') ~= 0, ...
        'Missing %s. Install/enable WLAN and Communications Toolboxes.', ...
        required{k});
end
validateattributes(cfg.modulationOrder, {'numeric'}, ...
    {'scalar','integer','positive'});
assert(cfg.modulationOrder == 64, 'This generator requires 64-QAM.');
validateattributes(cfg.numDataSymbols, {'numeric'}, ...
    {'scalar','integer','positive'});
assert(cfg.numDataSymbols == 1, ...
    'Exactly 104 targets requires cfg.numDataSymbols = 1.');
validateattributes(cfg.saveMeta, {'logical'}, {'scalar'});
validateattributes(cfg.includeLLTF, {'logical'}, {'scalar'});
assert(strcmp(cfg.labelMode,'channel') && ~cfg.includeLLTF && cfg.saveMeta, ...
    'The experiment readers require X128, channel labels and split metadata.');
validateattributes(cfg.generateTrainValTest, {'logical'}, {'scalar'});
validateattributes(cfg.generateBER, {'logical'}, {'scalar'});
validateattributes(cfg.selfTestOnly, {'logical'}, {'scalar'});
validateattributes(cfg.smokeTest, {'logical'}, {'scalar'});
validateattributes(cfg.seed, {'numeric'}, ...
    {'scalar','integer','nonnegative','finite'});
validateattributes(cfg.berSeedOffset, {'numeric'}, ...
    {'scalar','integer','positive','finite'});
assert(cfg.generateTrainValTest || cfg.generateBER || cfg.selfTestOnly, ...
    'Enable at least one dataset family or cfg.selfTestOnly.');
for n = [cfg.trainPerCondition cfg.valPerCondition ...
        cfg.testPerCondition cfg.berPerCondition]
    validateattributes(n, {'numeric'}, {'scalar','integer','positive','finite'});
end
snrGrids = {cfg.snr, cfg.snrBER};
for k = 1:numel(snrGrids)
    grid = snrGrids{k};
    validateattributes(grid, {'numeric'}, {'vector','nonempty','integer','finite'});
    assert(numel(unique(grid)) == numel(grid), 'Duplicate SNR conditions.');
end
assert(numel(cfg.channels) == numel(cfg.channelKeys), ...
    'Channel profiles and channel keys must have equal lengths.');
assert(cfg.tailZeros >= cfg.maxSyncOffset, ...
    'tailZeros must be at least maxSyncOffset.');

ofdmInfo = wlanNonHTOFDMInfo('NonHT-Data', cfg.channelBandwidth);
lltfInfo = wlanNonHTOFDMInfo('L-LTF', cfg.channelBandwidth);
cfg.nFFT = ofdmInfo.FFTLength;
cfg.cpLength = ofdmInfo.CPLength;
cfg.activeFFTIndices = ofdmInfo.ActiveFFTIndices(:);
cfg.activeFrequencyIndices = ofdmInfo.ActiveFrequencyIndices(:);
cfg.dataIndices = ofdmInfo.DataIndices(:);
cfg.pilotIndices = ofdmInfo.PilotIndices(:);
cfg.dataFFTIndices = cfg.activeFFTIndices(cfg.dataIndices);
cfg.pilotFFTIndices = cfg.activeFFTIndices(cfg.pilotIndices);
cfg.nullFFTIndices = setdiff((1:cfg.nFFT).', cfg.activeFFTIndices);
cfg.numActive = numel(cfg.activeFFTIndices);
cfg.numData = numel(cfg.dataIndices);
cfg.numPilots = numel(cfg.pilotIndices);
cfg.numBPSCS = log2(cfg.modulationOrder);
cfg.nBits = cfg.numData*cfg.numBPSCS*cfg.numDataSymbols;
cfg.fftGain = cfg.nFFT / sqrt(cfg.numActive);
cfg.txPilots = repmat([1;1;1;-1], 1, cfg.numDataSymbols);
assert(cfg.nFFT == 64 && cfg.cpLength == 16 && ...
    cfg.numActive == 52 && cfg.numData == 48 && cfg.numPilots == 4, ...
    'This generator requires the CBW20 non-HT OFDM allocation.');
assert(isequal(sort([cfg.dataIndices; cfg.pilotIndices]), ...
    (1:cfg.numActive).'), 'DATA and pilot indices must partition active tones.');
assert(isequal(cfg.activeFrequencyIndices, [-26:-1 1:26].'), ...
    'Unexpected active-tone order.');
assert(isequal(cfg.activeFrequencyIndices(cfg.pilotIndices), [-21;-7;7;21]), ...
    'Unexpected pilot-tone order.');
assert(isequal(cfg.activeFFTIndices, lltfInfo.ActiveFFTIndices(:)), ...
    'L-LTF and DATA active-tone ordering must match.');
assert(ofdmInfo.SampleRate == cfg.sampleRate, 'Sample-rate mismatch.');

phy = wlanNonHTConfig('ChannelBandwidth', cfg.channelBandwidth);
cfg.txLLTF = wlanLLTF(phy);
cfg.lltfLength = numel(cfg.txLLTF);
cfg.lltfCPLength = cfg.lltfLength - 2*cfg.nFFT;
assert(cfg.lltfLength == 160 && cfg.lltfCPLength == 32, ...
    'Unexpected L-LTF length.');
ref = wlanLLTFDemodulate(cfg.txLLTF, cfg.channelBandwidth, 1);
cfg.lltfReference = mean(ref, 2);
cfg.lltfReference = cfg.lltfReference(:);
cfg.nLLTFInput = 4*cfg.nFFT;
cfg.nDataInput = 2*cfg.nFFT*cfg.numDataSymbols;
cfg.nX = double(cfg.includeLLTF)*cfg.nLLTFInput + cfg.nDataInput;
cfg.nY = 2*cfg.numActive*cfg.numDataSymbols;
assert(ismember(cfg.nX, [128 384]) && cfg.nY == 104, ...
    'Unexpected input/target width.');

if cfg.smokeTest
    cfg.trainPerCondition = 2;
    cfg.valPerCondition = 2;
    cfg.testPerCondition = 2;
    cfg.berPerCondition = 2;
    cfg.robustPerCondition = 2;
end
% Table II. The benchmark is exported from the very same bursts as Stage 2.
stage1 = cfg;
stage1.stage = 1;
stage1.snr = -3:3:18;
stage1.snrBER = stage1.snr;
stage1.trainImpairmentMode = 'none';
stage1.testImpairmentMode = 'none';
stage1.trainCFONormStd = 0;
stage1.trainTimingStdSamples = 0;
stage1.cfoNormGrid = 0;
stage1.timingOffsetGrid = 0;
stage1.generateRobustness = false;
stage1.generateJoint = false;
stage1.saveLLTFSidecar = false;
stage1.saveNominalChannel = false;
validateImpairments(stage1);
validateConditionSeeds(stage1);
validateImpairments(cfg);
validateConditionSeeds(cfg);
runSelfTests(cfg);
runImpairmentSelfTests(cfg);
runGaussianSelfTests(cfg);
runBenchmarkSelfTests(cfg);
if cfg.selfTestOnly
    fprintf('Self-tests passed. Dataset generation skipped.\n');
    return;
end
generateAllDatasets(rootDir, stage1, cfg);

%% Local functions
function generateAllDatasets(rootDir, stage1, stage2)
    % Build the complete set off the training paths. Preserve previous runs
    % together so their data can be restored with the original checkpoints.
    if stage2.smokeTest
        rootDir = fullfile(rootDir, 'smoke');
        ensureDirectory(rootDir);
    end
    work = tempname(rootDir);
    ensureDirectory(work);
    cleanup = onCleanup(@() rmdir(work, 's'));
    benchmark = fullfile('Benchmark', 'dataset_for_bench');
    if stage2.generateTrainValTest
        folders = {'exp1_dataset', 'exp2_dataset', benchmark};
    else
        folders = {fullfile(benchmark, 'ber')};
    end
    if stage2.generateBER
        folders = [folders, {'exp1_dataset_for_ber', 'exp2_dataset_for_ber'}];
    end
    generateExperiment(stage1, fullfile(work,'exp1_dataset'), ...
        fullfile(work,'exp1_dataset_for_ber'), '');
    generateExperiment(stage2, fullfile(work,'exp2_dataset'), ...
        fullfile(work,'exp2_dataset_for_ber'), fullfile(work,benchmark));
    publishDatasets(rootDir, work, folders);
    clear cleanup;
    fprintf('All selected datasets are ready in %s\n', rootDir);
end

function generateExperiment(cfg, outDir, berDir, benchDir)
    fprintf('\n[Stage %d] SNR %s dB, training/validation offsets: %s\n', ...
        cfg.stage, mat2str(cfg.snr), cfg.trainImpairmentMode);
    if cfg.generateTrainValTest
        completeFile = beginOutputFolder(outDir, 'DATASET_COMPLETE.txt');
        writeDatasetInfo(outDir, cfg, 'train_val_test');
        writeConstellationTable(outDir, cfg);
        if cfg.stage == 2
            ensureDirectory(benchDir);
        end
        splits = {'train','val','test'};
        counts = [cfg.trainPerCondition cfg.valPerCondition cfg.testPerCondition];
        seedOffsets = [1000000 3000000 5000000];
        shuffleOffsets = [3000 7000 11000];
        for k = 1:numel(splits)
            tag = splits{k};
            data = generateGrid(cfg, cfg.snr, counts(k), cfg.seed+seedOffsets(k), tag);
            order = writeDataset(outDir, tag, '', data, cfg.seed+shuffleOffsets(k), cfg);
            if cfg.stage == 2
                if strcmp(tag,'test')
                    writeBenchmarkTests(benchDir, cfg, data, order, lmmseModel, files);
                else
                    files.(tag) = writeBenchmarkSplit(benchDir, cfg, tag, data, order);
                    if strcmp(tag,'train')
                        lmmseModel = fitBenchmarkPrior(data.y(order,:));
                    end
                end
            end
            clear data;
        end
        writeManifest(completeFile, cfg);
    end

    if cfg.generateBER
        % Separate held-out seeds. Fixed offsets reuse the clean prefix.
        writeBERConditions(cfg, berDir, benchDir);
        if cfg.generateRobustness
            generateRobustness(cfg, berDir, benchDir);
            copyfile(fullfile(berDir,'robustness_index.csv'), ...
                fullfile(benchDir,'ber','robustness_index.csv'));
        end
    end
end

function writeBERConditions(cfg, berDir, benchDir)
    marker = beginOutputFolder(berDir, 'BER_DATASET_COMPLETE.txt');
    writeDatasetInfo(berDir, cfg, 'ber');
    writeConstellationTable(berDir, cfg);
    if cfg.stage == 2
        pairedDir = fullfile(benchDir, 'ber');
        if strcmp(cfg.currentScenario.mode,'fixed')
            pairedDir = fullfile(pairedDir, 'robustness', cfg.currentScenario.name);
        end
        ensureDirectory(pairedDir);
    end
    for ci = 1:numel(cfg.channels)
        for si = 1:numel(cfg.snrBER)
            snrDb = cfg.snrBER(si);
            seed = cfg.seed + cfg.berSeedOffset + 10000*ci + 100*si;
            data = generateCondition(cfg, ci, snrDb, cfg.berPerCondition, seed, true);
            suffix = sprintf('_%s_%ddb', char(cfg.channelKeys(ci)), snrDb);
            writeDataset(berDir, 'ber', suffix, data, [], cfg);
            if cfg.stage == 2
                % DATA, H, bits, TX and impairment metadata are already stored
                % in the corresponding exp2_dataset_for_ber scenario.
                ls = benchmarkObservations(data.raw_x, cfg);
                writematrix(data.raw_x, fullfile(pairedDir,['ber_raw_x' suffix '.csv']));
                writematrix(packRows(ls), fullfile(pairedDir,['ber_ls_x' suffix '.csv']));
            end
        end
    end
    writeBERManifest(marker, cfg);
end

%% Stage 2 L-LTF benchmark for Benchmark/train_benchmarks.py
function result = packRows(z)
    result = single([real(z) imag(z)]);
    assert(all(isfinite(result(:))), 'Nonfinite benchmark features.');
end

function z = unpackRows(packed)
    half = size(packed,2)/2;
    z = complex(double(packed(:,1:half)), double(packed(:,half+1:end)));
end

function [ls, variance] = benchmarkObservations(raw, cfg)
    % raw is the actual received window, including the 32-sample guard.
    % Match experiment2.rb_spectrum and its LLTF_LMMSE_ESTN0 observation.
    assert(size(raw,2)==2*cfg.lltfLength, 'Expected 160 packed complex samples.');
    n = size(raw,1);
    ls = complex(zeros(n,cfg.numActive));
    variance = zeros(n,1);
    first = cfg.lltfCPLength+(1:cfg.nFFT);
    second = first+cfg.nFFT;
    for start = 1:4096:n
        rows = start:min(start+4095,n);
        rx = unpackRows(raw(rows,:));
        a = fftshift(fft(rx(:,first),[],2),2)/cfg.fftGain;
        b = fftshift(fft(rx(:,second),[],2),2)/cfg.fftGain;
        a = a(:,cfg.activeFFTIndices);
        b = b(:,cfg.activeFFTIndices);
        ls(rows,:) = (a+b)./(2*cfg.lltfReference.');
        % Two independent LTSs: difference power = 2*N0, mean noise = N0/2.
        variance(rows) = mean(abs(a-b).^2,2)/4;
    end
    assert(all(isfinite(ls(:))) && all(isfinite(variance)), 'Invalid L-LTF estimates.');
end

function model = fitBenchmarkPrior(trainY)
    % Rows hold h^T. Estimate E[(h-mu)(h-mu)^H] using training labels only.
    h = unpackRows(trainY);
    model.train_rows = size(h,1);
    model.mean = mean(h,1);
    centered = h-model.mean;
    covariance = centered.'*conj(centered)/model.train_rows;
    covariance = (covariance+covariance')/2;
    [vectors, values] = eig(covariance,'vector');
    model.vectors = vectors;
    model.values = max(real(values(:).'),0);
    model.ridge = max(mean(model.values)*1e-10,1e-14);
end

function estimate = applyBenchmarkLMMSE(model, ls, variance)
    % Same affine, full-tone estimator as experiment2.rb_LinearMMSE.
    modes = (ls-model.mean)*conj(model.vectors);
    gains = model.values./(model.values+variance(:)+model.ridge);
    estimate = model.mean+(modes.*gains)*model.vectors.';
end

function writeBenchmarkMeta(path, cfg, data, rows, sampleID)
    channelID = data.channel_id(rows);
    keys = cfg.channelKeys(double(channelID));
    meta = table(sampleID(:),channelID(:),keys(:),data.snr_db(rows), ...
        'VariableNames',{'sample_id','channel_id','channel_key','snr_db'});
    writetable(meta,path);
end

function files = writeBenchmarkSplit(outDir, cfg, tag, data, order)
    files.raw_x = [tag '_raw_x.csv'];
    files.ls_x = [tag '_ls_x.csv'];
    files.y = [tag '_y.csv'];
    files.meta = [tag '_meta.csv'];
    raw = data.raw_x(order,:);
    writematrix(raw,fullfile(outDir,files.raw_x));
    ls = benchmarkObservations(raw,cfg);
    writematrix(packRows(ls),fullfile(outDir,files.ls_x));
    writematrix(data.y(order,:),fullfile(outDir,files.y));
    writeBenchmarkMeta(fullfile(outDir,files.meta),cfg,data,order,(1:numel(order)).');
end

function writeBenchmarkTests(outDir, cfg, data, order, lmmseModel, files)
    snrs = cfg.snr(:);
    n = numel(snrs);
    counts = zeros(n,1);
    lsNMSE = zeros(n,1);
    lmmseNMSE = zeros(n,1);
    for k = 1:n
        % sample_id maps back to the shuffled Stage 2 test CSV (one-based).
        sampleID = find(data.snr_db(order)==snrs(k));
        rows = order(sampleID);
        counts(k) = numel(rows);
        assert(counts(k)==numel(cfg.channels)*cfg.testPerCondition, ...
            'Incomplete benchmark test set at %g dB.',snrs(k));
        suffix = sprintf('_snr_%sdb.csv', strrep(sprintf('%d',snrs(k)),'-','m'));
        item.channel_key = 'tgn_a_to_f';
        item.delay_profile = 'Model-A-to-F-integrated';
        item.snr_db = snrs(k);
        item.raw_x = ['test_raw_x' suffix];
        item.ls_x = ['test_ls_x' suffix];
        item.lmmse_x = ['test_fft_lmmse' suffix];
        item.y = ['test_y' suffix];
        item.meta = ['test_meta' suffix];
        item.num_rows = counts(k);
        conditions(k) = item; %#ok<AGROW>
        raw = data.raw_x(rows,:);
        [ls,variance] = benchmarkObservations(raw,cfg);
        lmmse = applyBenchmarkLMMSE(lmmseModel,ls,variance);
        target = data.y(rows,:);
        writematrix(raw,fullfile(outDir,item.raw_x));
        writematrix(packRows(ls),fullfile(outDir,item.ls_x));
        writematrix(packRows(lmmse),fullfile(outDir,item.lmmse_x));
        writematrix(target,fullfile(outDir,item.y));
        writeBenchmarkMeta(fullfile(outDir,item.meta),cfg,data,rows,sampleID);
        h = unpackRows(target);
        power = sum(abs(h(:)).^2);
        assert(isfinite(power) && power>0,'Invalid benchmark test target energy.');
        lsNMSE(k) = sum(abs(ls(:)-h(:)).^2)/power;
        lmmseNMSE(k) = sum(abs(lmmse(:)-h(:)).^2)/power;
    end
    metrics = table(snrs,lsNMSE,10*log10(max(lsNMSE,realmin)), ...
        lmmseNMSE,10*log10(max(lmmseNMSE,realmin)),counts, ...
        'VariableNames',{'SNR_dB','FFT_LS_NMSE','FFT_LS_NMSE_dB', ...
        'FFT_LMMSE_NMSE','FFT_LMMSE_NMSE_dB','Num_Samples'});
    manifest = benchmarkManifest(cfg,files,conditions);
    writetable(metrics,fullfile(outDir,manifest.classical_benchmark_csv));
    writetable(metrics(:,[1 2 3 6]),fullfile(outDir,manifest.fft_ls_result_csv));
    writetable(metrics(:,[1 4 5 6]),fullfile(outDir,manifest.fft_lmmse_result_csv));
    save(fullfile(outDir,manifest.fft_lmmse_model_mat),'lmmseModel');
    save(fullfile(outDir,'dataset_manifest.mat'),'manifest');
    writeJSON(fullfile(outDir,'dataset_manifest.json'),manifest);
    fid = fopen(fullfile(outDir,'DATASET_COMPLETE.txt'),'w');
    assert(fid>=0,'Cannot write benchmark completion marker.');
    cleanup = onCleanup(@() fclose(fid));
    fprintf(fid,'Benchmark dataset generation completed.\n');
    fprintf(fid,'SNR grid: %s dB\n',mat2str(cfg.snr));
    fprintf(fid,'Train rows: %d\nValidation rows: %d\nTest rows per SNR: %d\n', ...
        manifest.train_rows,manifest.val_rows,manifest.test_rows_per_snr);
    clear cleanup;
end

function manifest = benchmarkManifest(cfg, files, conditions)
    manifest.format_version = 2;
    manifest.generator = 'gendata.m';
    manifest.channel_bandwidth = cfg.channelBandwidth;
    manifest.sample_rate_hz = cfg.sampleRate;
    manifest.seed = cfg.seed;
    manifest.snr_list_db = cfg.snr;
    manifest.train_rows_per_condition = cfg.trainPerCondition;
    manifest.val_rows_per_condition = cfg.valPerCondition;
    manifest.test_rows_per_condition = cfg.testPerCondition;
    manifest.channel_keys = cellstr(cfg.channelKeys(:));
    manifest.channel_profiles = cellstr(cfg.channels(:));
    manifest.channels_are_integrated_in_test_files = true;
    manifest.train_and_val_are_balanced_and_shuffled = true;
    manifest.test_reuses_clean_channel_and_unit_noise_across_snr = false;
    manifest.raw_input_mode = 'paper160';
    manifest.raw_complex_samples = cfg.lltfLength;
    manifest.raw_columns = 2*cfg.lltfLength;
    manifest.occupied_subcarriers = cfg.numActive;
    manifest.ls_columns = 2*cfg.numActive;
    manifest.target_columns = cfg.nY;
    manifest.packing = '[real components, imaginary components]';
    manifest.lltf_total_complex_samples = cfg.lltfLength;
    manifest.reference_lltf_power = mean(abs(cfg.txLLTF(cfg.lltfCPLength+1:end)).^2);
    manifest.train_rows = numel(cfg.channels)*numel(cfg.snr)*cfg.trainPerCondition;
    manifest.val_rows = numel(cfg.channels)*numel(cfg.snr)*cfg.valPerCondition;
    manifest.test_rows_per_snr = numel(cfg.channels)*cfg.testPerCondition;
    manifest.files = files;
    manifest.test_conditions = conditions;
    manifest.classical_benchmark_csv = 'classical_nmse_vs_snr.csv';
    manifest.fft_ls_result_csv = 'fft_ls_nmse_vs_snr.csv';
    manifest.fft_lmmse_result_csv = 'fft_lmmse_nmse_vs_snr.csv';
    manifest.fft_lmmse_model_mat = 'fft_lmmse_model.mat';
    manifest.lmmse_definition = ['Training-only channel mean and covariance; ' ...
        'per-burst variance from the difference of the two received LTSs.'];
    manifest.stage2_dataset = '../../exp2_dataset';
    manifest.stage2_dataset_info = '../../exp2_dataset/dataset_info.json';
    manifest.row_alignment = ['sample_id is the 1-based row of the matching Stage 2 split, ' ...
        'including its *_impairments.csv noise, CFO, TO and seed metadata.'];
    manifest.channel_target = cfg.channelTarget;
    manifest.training_impairment_distribution = impairmentDistribution(cfg,cfg.trainImpairmentMode);
    manifest.validation_impairment_distribution = manifest.training_impairment_distribution;
    manifest.test_impairment_distribution = impairmentDistribution(cfg,splitImpairmentMode(cfg,'test'));
    manifest.snr_definition = 'received useful clean L-LTF power / time noise variance';
    if cfg.generateBER
        manifest.ber.input_directory = 'ber';
        manifest.ber.stage2_directory = '../../exp2_dataset_for_ber';
        manifest.ber.inputs = 'ber_{raw_x,ls_x}_<channel_key>_<integer_snr>db.csv';
        manifest.ber.row_alignment = ['Same scenario, channel, SNR and row in Stage 2 ' ...
            'ber_{x,y,tx,bits,impairments} files.'];
        manifest.ber.rows_per_condition = cfg.berPerCondition;
        if cfg.generateRobustness
            manifest.ber.scenario_index = 'ber/robustness_index.csv';
            manifest.ber.paired_rows_per_condition = cfg.robustPerCondition;
            manifest.ber.cfo_norm_grid = cfg.cfoNormGrid;
            manifest.ber.timing_offset_grid_samples = cfg.timingOffsetGrid;
        end
    end
end

function runBenchmarkSelfTests(cfg)
    % A complex gain detects swapped real/imaginary halves and conjugation.
    gain = 0.7-0.25i;
    raw = packComplex(gain*cfg.txLLTF);
    [ls,variance] = benchmarkObservations(raw,cfg);
    assert(max(abs(ls-gain))<2e-6 && variance<1e-12, 'Benchmark L-LTF packing failed.');
    tones = 1:cfg.numActive;
    labels = packRows([exp(1i*tones); exp(-1i*tones); zeros(1,cfg.numActive)]);
    model = fitBenchmarkPrior(labels);
    h = unpackRows(labels);
    centered = h-mean(h,1);
    covariance = centered.'*conj(centered)/size(h,1);
    noise = 0.15;
    normalMatrix = covariance+(noise+model.ridge)*eye(cfg.numActive);
    direct = model.mean.'+covariance*(normalMatrix \ (ls-model.mean).');
    filtered = applyBenchmarkLMMSE(model,ls,noise);
    assert(max(abs(filtered-direct.'))<1e-9,'Benchmark LMMSE orientation failed.');
end

function data = emptyDataset(cfg, n, saveBits)
    if nargin < 3
        saveBits = false;
    end
    data.x = zeros(n, cfg.nX, 'single');
    data.y = zeros(n, cfg.nY, 'single');
    if cfg.stage == 2
        data.raw_x = zeros(n, 2*cfg.lltfLength, 'single');
    end
    if cfg.saveLLTFSidecar
        data.lltf = zeros(n, cfg.nLLTFInput, 'single');
    end
    if cfg.saveNominalChannel
        data.h_nominal = zeros(n, 2*cfg.numActive, 'single');
    end
    % Numeric table columns are created here so shuffling cannot desynchronize.
    fields = impairmentFields();
    for q = 1:numel(fields)
        data.(fields{q}) = zeros(n,1);
    end
    if saveBits
        data.bits = zeros(n, cfg.nBits, 'uint8');
        % In channel mode, BER also saves known TX QAM, allowing independent
        % verification of the bit labels (H itself cannot be hard-decoded).
        if strcmp(cfg.labelMode, 'channel')
            data.tx = zeros(n, cfg.nY, 'single');
        end
    end
    data.channel_id = zeros(n,1,'uint8');
    data.snr_db = zeros(n,1);
end

function data = generateGrid(cfg, snrs, nPerCondition, seed, tag)
    cfg.currentScenario.mode = splitImpairmentMode(cfg,tag);
    cfg.currentScenario.name = [tag '_' cfg.currentScenario.mode];
    total = numel(cfg.channels)*numel(snrs)*nPerCondition;
    data = emptyDataset(cfg, total);
    names = fieldnames(data);
    row = 0;
    for channelIndex = 1:numel(cfg.channels)
        for snrIndex = 1:numel(snrs)
            conditionSeed = seed + 10000*channelIndex + 100*snrIndex;
            part = generateCondition(cfg, channelIndex, snrs(snrIndex), ...
                nPerCondition, conditionSeed);
            rows = row + (1:nPerCondition);
            for f = 1:numel(names)
                name = names{f};
                data.(name)(rows,:) = part.(name);
            end
            row = row + nPerCondition;
            fprintf('[%s] %s %3d dB: %d/%d rows\n', tag, ...
                char(cfg.channelKeys(channelIndex)), snrs(snrIndex), row, total);
        end
    end
    assert(row == total && size(data.x,1) == total && size(data.y,1) == total, ...
        'Mixed split row count mismatch.');
    if cfg.saveMeta
        assert(numel(data.channel_id) == total && numel(data.snr_db) == total, ...
            'Mixed split metadata row count mismatch.');
        for channelIndex = 1:numel(cfg.channels)
            for snrIndex = 1:numel(snrs)
                count = sum(data.channel_id == channelIndex & ...
                    data.snr_db == snrs(snrIndex));
                assert(count == nPerCondition, ...
                    'Mixed split has an unbalanced channel/SNR condition.');
            end
        end
    end
end

function data = generateCondition(cfg, channelIndex, snrDb, nRows, seed, saveBits)
    if nargin < 6
        saveBits = false;
    end
    rng(seed, 'twister');
    profile = cfg.channels(channelIndex);
    tgn = wlanTGnChannel( ...
        'SampleRate', cfg.sampleRate, ...
        'DelayProfile', char(profile), ...
        'CarrierFrequency', cfg.carrierFrequency, ...
        'EnvironmentalSpeed', cfg.environmentalSpeedKmh, ...
        'NumTransmitAntennas', 1, 'NumReceiveAntennas', 1, ...
        'LargeScaleFadingEffect', 'None', ...
        'NormalizePathGains', true, 'NormalizeChannelOutputs', true, ...
        'RandomStream', 'Global stream');
    if profile == "Model-D" || profile == "Model-E"
        tgn.FluorescentEffect = false;
    end
    cleanup = onCleanup(@() release(tgn));
    data = emptyDataset(cfg, nRows, saveBits);
    data.channel_id(:) = channelIndex;
    data.snr_db(:) = snrDb;
    offsetRng = RandStream('mt19937ar', ...
        'Seed', mod(double(seed)+cfg.impairmentSeedOffset, 2^32));
    burstLength = cfg.lltfLength + (cfg.nFFT+cfg.cpLength)*cfg.numDataSymbols;
    % Draw from the LOCAL offset RNG before waveform generation. This neither
    % advances nor replaces the global waveform/channel/AWGN random stream.
    cfoPlan = zeros(nRows,1);
    timingPlan = zeros(nRows,1);
    timingContinuousPlan = zeros(nRows,1);
    for r = 1:nRows
        [cfoPlan(r),timingPlan(r),timingContinuousPlan(r)] = ...
            drawImpairments(cfg,offsetRng);
    end
    assert(all(isfinite(cfoPlan)) && all(isfinite(timingContinuousPlan)), ...
        'Nonfinite Gaussian draw: reduce the configured standard deviations.');
    [cfg,followingSymbols] = planTimingBuffer(cfg,timingPlan);
    symbolLength = cfg.nFFT+cfg.cpLength;

    for n = 1:nRows
        bits = randi([0 1], cfg.numData*cfg.numBPSCS, cfg.numDataSymbols);
        txConstellation = wlanConstellationMap(bits, cfg.numBPSCS);
        txActive = assembleActiveTones(txConstellation, cfg.txPilots, cfg);
        txData = modulateData(txConstellation, cfg);
        % REAL following OFDM symbols make late windows see adjacent-symbol
        % interference. Usually one is enough; Gaussian tails may need more.
        nextData = complex(zeros(followingSymbols*symbolLength,1));
        for q = 1:followingSymbols
            nextBits = randi([0 1],cfg.numData*cfg.numBPSCS,1);
            rows = (q-1)*symbolLength+(1:symbolLength);
            nextData(rows) = modulateData( ...
                wlanConstellationMap(nextBits,cfg.numBPSCS),cfg);
        end
        paddedTx = [complex(zeros(cfg.headZeros,1)); cfg.txLLTF; ...
            txData; nextData; complex(zeros(cfg.tailZeros,1))];
        reset(tgn);
        cleanRx = tgn(paddedTx);
        nominalFirst = nominalBurstStart(cleanRx,cfg,burstLength);
        nominalLLTF = cleanRx(nominalFirst+(0:cfg.lltfLength-1));
        signalPower = mean(abs(nominalLLTF(cfg.lltfCPLength+1:end)).^2);
        assert(isfinite(signalPower) && signalPower > 0, 'Invalid L-LTF power.');
        noiseVariance = signalPower/10^(snrDb/10);
        % Full-buffer AWGN is reused across all offset levels of this seed.
        noise = sqrt(noiseVariance/2)*(randn(size(cleanRx))+1i*randn(size(cleanRx)));
        cfoNorm = cfoPlan(n);
        timingSamples = timingPlan(n);
        cfoHz = cfoNorm*cfg.sampleRate/cfg.nFFT;
        relativeSamples = (0:numel(cleanRx)-1).'-(nominalFirst-1);
        % Continuous phase across L-LTF and DATA, phase zero at nominal L-LTF.
        impairedRx = applyCFO(cleanRx,cfoHz,cfg.sampleRate,relativeSamples)+noise;
        windowFirst = nominalFirst+timingSamples;
        take = windowFirst+(0:burstLength-1);
        assert(take(1)>=1 && take(end)<=numel(cleanRx), 'Timing crop outside buffer.');
        noisyBurst = impairedRx(take);
        cleanShifted = cleanRx(take); % only for a model-mismatch diagnostic
        noisyLLTF = noisyBurst(1:cfg.lltfLength);
        if cfg.stage == 2
            % Capture the actual guard interval too, including its own noise.
            data.raw_x(n,:) = packComplex(noisyLLTF);
        end
        receivedData = noisyBurst(cfg.lltfLength+1:end);
        blocks = reshape(receivedData,cfg.nFFT+cfg.cpLength,cfg.numDataSymbols);
        usefulData = blocks(cfg.cpLength+1:end,:);
        data.x(n,:) = packInput(noisyLLTF,usefulData,cfg);

        hNominal = channelReference(nominalLLTF,cfg);
        % For y[n]=x[n+delta], DFT shift factor is exp(+j*2*pi*k*delta/N).
        % This target remains data-independent even when CP protection fails.
        hWindow = hNominal.*exp(1i*2*pi*cfg.activeFrequencyIndices*timingSamples/cfg.nFFT);
        if strcmp(cfg.channelTarget,'window')
            hTarget = hWindow;
        else
            hTarget = hNominal;
        end
        if strcmp(cfg.labelMode,'channel')
            data.y(n,:) = packComplex(hTarget);
        else
            data.y(n,:) = packComplex(txActive);
        end
        if cfg.saveLLTFSidecar
            data.lltf(n,:) = packComplex(noisyLLTF(cfg.lltfCPLength+1:end));
        end
        if cfg.saveNominalChannel
            data.h_nominal(n,:) = packComplex(hNominal);
        end
        if saveBits
            data.bits(n,:) = uint8(bits(:).');
            if strcmp(cfg.labelMode,'channel')
                data.tx(n,:) = packComplex(txActive);
            end
        end
        cleanDataFreq = demodulateData(cleanShifted(cfg.lltfLength+1:end),cfg);
        idealDiagonal = bsxfun(@times,hWindow,txActive);
        mismatchEnergy = sum(abs(cleanDataFreq(:)-idealDiagonal(:)).^2);
        data.source_row(n) = n;
        data.condition_seed(n) = seed;
        data.cfo_norm(n) = cfoNorm;
        data.cfo_hz(n) = cfoHz;
        data.cfo_ppm(n) = cfoHz/cfg.carrierFrequency*1e6;
        data.timing_offset_samples(n) = timingSamples;
        data.timing_offset_continuous_samples(n) = timingContinuousPlan(n);
        data.buffer_head_samples(n) = cfg.headZeros;
        data.buffer_tail_samples(n) = cfg.tailZeros;
        data.following_data_symbols(n) = followingSymbols;
        data.timing_offset_seconds(n) = timingSamples/cfg.sampleRate;
        data.noise_var_time(n) = noiseVariance;
        data.noise_var_freq(n) = noiseVariance*cfg.nFFT/cfg.fftGain^2;
        data.noise_var_lltf_ls(n) = data.noise_var_freq(n)/2;
        data.nominal_start_index(n) = nominalFirst;
        data.window_start_index(n) = windowFirst;
        data.diagonal_model_nmse(n) = mismatchEnergy/max(sum(abs(idealDiagonal(:)).^2),realmin);
    end
    clear cleanup;
end

function waveform = modulateData(symbols, cfg)
    waveform = cfg.fftGain * ofdmmod(symbols, cfg.nFFT, cfg.cpLength, ...
        cfg.nullFFTIndices, cfg.pilotFFTIndices, cfg.txPilots);
end

function active = assembleActiveTones(dataSymbols, pilotSymbols, cfg)
    assert(isequal(size(dataSymbols), [cfg.numData cfg.numDataSymbols]), ...
        'Unexpected DATA constellation dimensions.');
    assert(isequal(size(pilotSymbols), [cfg.numPilots cfg.numDataSymbols]), ...
        'Unexpected pilot constellation dimensions.');
    active = zeros(cfg.numActive, cfg.numDataSymbols, 'like', dataSymbols);
    active(cfg.dataIndices,:) = dataSymbols;
    active(cfg.pilotIndices,:) = pilotSymbols;
end

function symbols = demodulateData(waveform, cfg)
    % Extract ACTUAL received pilots, not the known transmitted pilot values.
    [dataSymbols, pilotSymbols] = ofdmdemod(waveform, cfg.nFFT, ...
        cfg.cpLength, cfg.cpLength, cfg.nullFFTIndices, cfg.pilotFFTIndices);
    symbols = assembleActiveTones(dataSymbols, pilotSymbols, cfg) / cfg.fftGain;
end

function h = channelReference(cleanLLTF, cfg)
    % Offset=1 uses the same useful L-LTF samples as the original X packing.
    demodulated = wlanLLTFDemodulate(cleanLLTF, cfg.channelBandwidth, 1);
    h = wlanLLTFChannelEstimate(demodulated, cfg.channelBandwidth, 1);
    h = h(:);
end

function row = packInput(receivedLLTF, usefulData, cfg)
    lltfPart = packComplex(receivedLLTF(cfg.lltfCPLength+1:end));
    dataPart = packComplex(usefulData);
    if cfg.includeLLTF
        row = [lltfPart dataPart];
    else
        row = dataPart;
    end
    assert(numel(row) == cfg.nX, 'Unexpected real input width.');
end

function row = packComplex(z)
    z = z(:);
    row = single([real(z).' imag(z).']);
end

function order = writeDataset(outDir, prefix, suffix, data, shuffleSeed, cfg)
    n = size(data.x,1);
    assert(isequal(size(data.x), [n cfg.nX]), 'Invalid X dimensions.');
    assert(isequal(size(data.y), [n cfg.nY]), 'Invalid Y dimensions.');
    order = (1:n).';
    if ~isempty(shuffleSeed)
        rng(shuffleSeed, 'twister');
        order = randperm(n).';
    end
    names = {'x','y'};
    if isfield(data,'lltf'), names{end+1} = 'lltf'; end
    if isfield(data,'h_nominal'), names{end+1} = 'h_nominal'; end
    if isfield(data, 'bits')
        verifyBERLabels(data, cfg);
        names{end+1} = 'bits';
        if isfield(data, 'tx')
            names{end+1} = 'tx';  % channel mode only, known transmitted QAM
        end
    end
    for k = 1:numel(names)
        name = names{k};
        value = data.(name)(order,:);
        assert(all(isfinite(value(:))), 'Nonfinite entries in %s.', name);
        writematrix(value, fullfile(outDir, [prefix '_' name suffix '.csv']));
    end

    metaPath = fullfile(outDir, [prefix '_meta' suffix '.csv']);
    if cfg.saveMeta && ~strcmp(prefix, 'ber')
        channel = cfg.channelKeys(double(data.channel_id(order)));
        channel = channel(:);
        snr_db = data.snr_db(order);
        snr_db = snr_db(:);
        assert(numel(channel) == n && numel(snr_db) == n, ...
            'Metadata row mismatch.');
        % Force ALL table variables to N-by-1, including N=1.
        writetable(table(channel, snr_db), metaPath);
    end
    fprintf('[write] %s%s: %d synchronized %s rows\n', ...
        prefix, suffix, n, strjoin(names, '/'));
    if cfg.stage == 1
        return;
    end
    % Keep *_meta.csv EXACTLY channel,snr_db for the existing Python reader.
    % Extended metadata lives in a separate file, including BER conditions.
    channel = cfg.channelKeys(double(data.channel_id(order)));
    channel = channel(:);
    snr_db = data.snr_db(order);
    meta = table(channel,snr_db(:),'VariableNames',{'channel','snr_db'});
    fields = impairmentFields();
    for q = 1:numel(fields)
        meta.(fields{q}) = data.(fields{q})(order,:);
    end
    writetable(meta,fullfile(outDir,[prefix '_impairments' suffix '.csv']));
    writeImpairmentStats(outDir,prefix,suffix,data);
end

function writeDatasetInfo(outDir, cfg, datasetFamily)
    info.schema = sprintf('ofdm_64qam_x%d_y104_%s_mixed_v8', cfg.nX, cfg.labelMode);
    info.dataset_family = datasetFamily;
    info.stage = cfg.stage;
    info.generator_version = cfg.generatorVersion;
    if strcmp(datasetFamily, 'ber')
        info.schema = sprintf('ofdm_64qam_x%d_y104_%s_ber_v8', cfg.nX, cfg.labelMode);
        info.available_splits = {'ber'};
    else
        info.available_splits = {'train','val','test'};
    end
    info.label_mode = cfg.labelMode;
    info.channel_label_reference = 'CLEAN nominal L-LTF H; optional analytic timing phase for receiver-window coordinates';
    info.channel_label_caveat = 'Noiseless L-LTF-based frequency-response reference; not instantaneous path-gain CSI at DATA time';
    info.ber_tx_qam_saved = strcmp(datasetFamily, 'ber') && strcmp(cfg.labelMode, 'channel');
    info.modulation_order = cfg.modulationOrder;
    info.num_data_symbols = cfg.numDataSymbols;
    info.input_columns = cfg.nX;
    info.target_columns = cfg.nY;
    info.include_lltf = cfg.includeLLTF;
    info.input_normalization = 'none after channel/noise; original OFDM and channel settings retained';
    if cfg.includeLLTF
        info.input_layout = '[Re(LTF1),Re(LTF2),Im(LTF1),Im(LTF2),Re(DATA),Im(DATA)]';
        info.input_slices_python.lltf_real = [0 128];
        info.input_slices_python.lltf_imag = [128 256];
        info.input_slices_python.data_real = [256 320];
        info.input_slices_python.data_imag = [320 384];
    else
        info.input_layout = '[Re(DATA64),Im(DATA64)]';
        info.input_slices_python.data_real = [0 64];
        info.input_slices_python.data_imag = [64 128];
    end
    info.constellation_mapping_file = 'qam64_mapping.csv';
    if strcmp(cfg.labelMode, 'channel')
        info.target_normalization = 'none; clean complex H in channel_target coordinates';
        info.target_layout = '[Re(H_active52),Im(H_active52)]';
        info.target_definition = 'nominal: H0(k); window: H0(k)*exp(+j*2*pi*k*timing_offset_samples/NFFT); excludes CFO and AWGN';
    else
        info.target_normalization = 'original wlanConstellationMap values; no per-row normalization';
        info.target_layout = '[Re(TX_active52),Im(TX_active52)]';
        info.target_definition = 'transmitted QAM DATA symbols and 4 fixed pilots';
    end
    info.target_is_channel = strcmp(cfg.labelMode, 'channel');
    info.target_is_spike_count = false;
    info.active_frequency_indices = cfg.activeFrequencyIndices(:).';
    info.active_fft_indices_matlab = cfg.activeFFTIndices(:).';
    info.data_active_indices_python = (cfg.dataIndices(:)-1).';
    info.pilot_active_indices_python = (cfg.pilotIndices(:)-1).';
    info.pilot_real = real(cfg.txPilots(:)).';
    info.pilot_imag = imag(cfg.txPilots(:)).';
    info.lltf_reference_real = real(cfg.lltfReference(:)).';
    info.lltf_reference_imag = imag(cfg.lltfReference(:)).';
    info.fft_length = cfg.nFFT;
    info.cp_length = cfg.cpLength;
    info.fft_gain = cfg.fftGain;
    info.sample_rate = cfg.sampleRate;
    info.carrier_frequency = cfg.carrierFrequency;
    info.environmental_speed_kmh = cfg.environmentalSpeedKmh;
    info.seed = cfg.seed;
    info.channel_keys = cellstr(cfg.channelKeys(:));
    info.channel_profiles = cellstr(cfg.channels(:));
    info.snr_train = cfg.snr;
    info.snr_validation = cfg.snr;
    info.snr_test = cfg.snr;
    info.train_val_test_storage = 'one shuffled X/Y pair per split; all channels and SNRs pooled';
    info.train_val_test_file_pattern = '{train,val,test}_{x,y}.csv';
    info.train_val_test_meta_file_pattern = '{train,val,test}_meta.csv';
    info.condition_sampling = 'same row count for every channel/SNR condition within each split';
    info.rows_shuffled = ~strcmp(datasetFamily, 'ber');
    info.split_seed_offsets = struct('train', 1000000, 'val', 3000000, ...
        'test', 5000000, 'ber', cfg.berSeedOffset);
    info.split_shuffle_seed_offsets = struct('train', 3000, 'val', 7000, 'test', 11000);
    info.snr_ber = cfg.snrBER;
    info.ber_rows_per_condition = cfg.berPerCondition;
    info.bits_per_row = cfg.nBits;
    info.bits_per_data_subcarrier = cfg.numBPSCS;
    info.bits_saved_for_ber = strcmp(datasetFamily, 'ber');
    info.bits_layout = 'DATA tone 1: b0...b5, DATA tone 2: b0...b5, ..., DATA tone 48';
    info.ber_scope = 'uncoded mapper-input DATA-bit BER; exclude all pilots';
    info.ber_seed_offset = cfg.berSeedOffset;
    info.condition_seed_rule = 'seed + split_offset + 10000*channel_index + 100*snr_index (1-based)';
    info.ber_file_pattern = 'ber_{x,y,bits}_<channel_key>_<integer_snr>db.csv';
    info.ber_tx_file_pattern = 'ber_tx_<channel_key>_<integer_snr>db.csv (channel mode only)';
    info.csv_header_for_x_y_bits = false;
    info.row_alignment = 'Within a split or BER condition, row n in x/y/optional bits/tx/meta is the same OFDM symbol';
    info.prediction_layout_for_ber = info.target_layout;
    if strcmp(cfg.labelMode, 'channel')
        info.ber_decoding = 'FFT of received useful DATA from X, divide by predicted complex H, then 64-QAM hard decision';
    else
        info.ber_decoding = '64-QAM hard decision on predicted transmitted DATA points';
    end
    info.completion_marker = 'DATASET_COMPLETE.txt';
    if strcmp(datasetFamily, 'ber')
        info.completion_marker = 'BER_DATASET_COMPLETE.txt';
    end
    info.train_rows_per_condition = cfg.trainPerCondition;
    info.val_rows_per_condition = cfg.valPerCondition;
    info.test_rows_per_condition = cfg.testPerCondition;
    info.train_rows = numel(cfg.channels)*numel(cfg.snr)*cfg.trainPerCondition;
    info.val_rows = numel(cfg.channels)*numel(cfg.snr)*cfg.valPerCondition;
    info.test_rows = numel(cfg.channels)*numel(cfg.snr)*cfg.testPerCondition;
    info.meta_saved_for_train_validation = cfg.saveMeta && ~strcmp(datasetFamily, 'ber');
    info.meta_columns = {'channel','snr_db'};
    info.meta_row_alignment = 'same permutation as X and Y; metadata is not model input';
    info.test_meta_saved = cfg.saveMeta && ~strcmp(datasetFamily, 'ber');
    info.ber_meta_saved = false;
    info.scope = 'uncoded L-LTF+DATA+following DATA; fixed pilots; clean-reference acquisition plus injected residual CFO/STO';
    info.snr_definition = 'received useful clean L-LTF power / time noise variance';
    info.loss = 'mean squared complex distance over all 52 complex target tones';
    info.channel_target = cfg.channelTarget;
    info.training_impairment_mode = cfg.trainImpairmentMode;
    info.validation_impairment_mode = cfg.trainImpairmentMode;
    info.test_impairment_mode = splitImpairmentMode(cfg,'test');
    info.training_impairment_distribution = impairmentDistribution(cfg,cfg.trainImpairmentMode);
    info.validation_impairment_distribution = info.training_impairment_distribution;
    info.test_impairment_distribution = impairmentDistribution(cfg,info.test_impairment_mode);
    % Keep the old range fields, but never describe an unbounded Gaussian by
    % the unused uniform limits. [] means no finite hard range for Gaussian.
    info.training_cfo_norm_range = [];
    info.training_timing_range_samples = [];
    if strcmp(cfg.trainImpairmentMode,'uniform')
        info.training_cfo_norm_range = cfg.trainCFONormRange;
        info.training_timing_range_samples = cfg.trainTimingRange;
    elseif strcmp(cfg.trainImpairmentMode,'none')
        info.training_cfo_norm_range = [0 0];
        info.training_timing_range_samples = [0 0];
    end
    if cfg.stage == 1
        info.lltf_sidecar_saved = false;
        info.nominal_channel_sidecar_saved = false;
        info.test_offsets = struct('cfo_norm',0,'timing_samples',0);
        info.ber_root_offsets = info.test_offsets;
        info.scope = 'uncoded L-LTF+DATA; fixed pilots; clean-reference timing, zero CFO and TO';
        writeJSON(fullfile(outDir,'dataset_info.json'),info);
        return;
    end
    info.gaussian_configuration = struct('cfo_norm_mean',0, ...
        'cfo_norm_std',cfg.trainCFONormStd, ...
        'cfo_hz_std',cfg.trainCFONormStd*cfg.sampleRate/cfg.nFFT, ...
        'timing_continuous_mean_samples',0, ...
        'timing_continuous_std_samples',cfg.trainTimingStdSamples, ...
        'timing_continuous_std_seconds',cfg.trainTimingStdSamples/cfg.sampleRate, ...
        'timing_quantization','round to nearest integer sample', ...
        'tail_policy','untruncated; no clipping or rejection', ...
        'empirical_recentering',false);
    info.offset_sampling = 'independent CFO and TO draws per row; constant within each burst; same law for every channel/SNR';
    info.impairment_rng = 'local RandStream(mt19937ar); seed=mod(condition_seed+impairmentSeedOffset,2^32)';
    info.impairment_seed_offset = cfg.impairmentSeedOffset;
    info.impairment_stats_file_pattern = '{split}_impairment_stats{condition_suffix}.csv';
    info.current_scenario = cfg.currentScenario;
    info.subcarrier_spacing_hz = cfg.sampleRate/cfg.nFFT;
    info.cfo_phase_origin = 'phase zero at nominal clean L-LTF start; continuous over entire buffer';
    info.timing_convention = 'positive delta: crop/FFT window LATE by delta integer samples; negative: EARLY';
    info.offset_scope = 'residual synchronization errors; no noisy packet acquisition or CFO correction';
    info.lltf_sidecar_saved = cfg.saveLLTFSidecar;
    info.lltf_sidecar_columns = cfg.nLLTFInput;
    info.lltf_sidecar_layout = '[Re(LTF1_64),Re(LTF2_64),Im(LTF1_64),Im(LTF2_64)]';
    info.nominal_channel_sidecar_saved = cfg.saveNominalChannel;
    info.impairment_meta_columns = [{'channel','snr_db'},impairmentFields()];
    info.impairment_meta_file_pattern = '{split}_impairments{condition_suffix}.csv';
    info.noise_variance_definition = 'complex variance E|w|^2; frequency=time*NFFT/fft_gain^2; two-LTF LS=frequency/2';
    info.diagonal_model_nmse_definition = 'sum|FFT(clean shifted DATA)-H_window.*S|^2/sum|H_window.*S|^2; excludes CFO/AWGN';
    info.channel_target_caveat = 'Outside an ISI-free FFT window H_window remains a coordinate reference, not an exact diagonal DATA channel';
    info.paired_robustness = 'same channel/SNR seed and source_row reuse bits, channel, full-buffer AWGN across offset levels';
    info.paired_prefix_rows = min(cfg.robustPerCondition,cfg.berPerCondition);
    info.cfo_norm_grid = cfg.cfoNormGrid;
    info.timing_offset_grid_samples = cfg.timingOffsetGrid;
    info.extra_following_data_symbols_minimum = 1;
    info.buffer_policy = 'Per-condition padding follows actual sampled TO; shared sweep envelope preserves clean/fixed row pairing';
    info.buffer_resource_limit_samples = cfg.maxBufferedSamples;
    info.buffer_geometry_columns = {'buffer_head_samples','buffer_tail_samples','following_data_symbols'};
    if strcmp(info.test_impairment_mode,'none')
        info.test_offsets = struct('cfo_norm',0,'timing_samples',0);
    else
        info.test_offsets = info.test_impairment_distribution;
    end
    info.ber_root_offsets = struct('cfo_norm',0,'timing_samples',0);
    info.notes = {'No true CFO/STO/H sidecar may enter neural input.', ...
        'X128 models use DATA only; L-LTF baselines have more observations.', ...
        'Existing Python input_data discards L-LTF from X384; its network is fixed at X128.', ...
        'LMMSE priors must be fitted using training rows only.', ...
        'Model-F/poor timing can violate the one-tap model even without CFO.'};
    writeJSON(fullfile(outDir,'dataset_info.json'),info);
end

function writeJSON(path, info)
    fid = fopen(path, 'w', 'n', 'UTF-8');
    assert(fid >= 0, 'Could not create %s.',path);
    cleanup = onCleanup(@() fclose(fid));
    fprintf(fid, '%s\n', jsonencode(info));
    clear cleanup;
end

function writeManifest(path, cfg)
    fid = fopen(path, 'w');
    assert(fid >= 0, 'Could not create DATASET_COMPLETE.txt.');
    cleanup = onCleanup(@() fclose(fid));
    fprintf(fid, 'schema: ofdm_64qam_x%d_y104_%s_mixed_v8\n', cfg.nX, cfg.labelMode);
    fprintf(fid, 'status: all requested dataset splits finished\n');
    fprintf(fid, 'x columns: %d; y columns: %d\n', cfg.nX, cfg.nY);
    fprintf(fid, 'label mode: %s\n', cfg.labelMode);
    if strcmp(cfg.labelMode, 'channel')
        fprintf(fid, 'y: 52 complex clean H, channelTarget=%s\n',cfg.channelTarget);
    else
        fprintf(fid, 'y: transmitted 64-QAM DATA and 4 fixed pilots\n');
    end
    fprintf(fid, 'Y is physical I/Q; the learner performs count decoding internally\n');
    fprintf(fid, 'storage: one shuffled X/Y pair per train/val/test split\n');
    fprintf(fid, 'SNR grid shared by train/val/test (dB): %s\n', mat2str(cfg.snr));
    fprintf(fid, 'conditions per split: %d\n', numel(cfg.channels)*numel(cfg.snr));
    fprintf(fid, 'optional train/validation/test metadata: %d\n', cfg.saveMeta);
    fprintf(fid, 'train rows: %d\n', ...
        numel(cfg.channels)*numel(cfg.snr)*cfg.trainPerCondition);
    fprintf(fid, 'validation rows: %d\n', ...
        numel(cfg.channels)*numel(cfg.snr)*cfg.valPerCondition);
    fprintf(fid, 'test rows: %d\n', ...
        numel(cfg.channels)*numel(cfg.snr)*cfg.testPerCondition);
    fprintf(fid, 'train files: train_x.csv, train_y.csv\n');
    fprintf(fid, 'validation files: val_x.csv, val_y.csv\n');
    fprintf(fid, 'test files: test_x.csv, test_y.csv\n');
    fprintf(fid, 'metadata rows are shuffled with the same permutation as X/Y\n');
    fprintf(fid, 'complex MSE = 2 * packed-real elementwise MSE\n');
    fprintf(fid, 'train/validation offset mode: %s; test mode: %s\n', ...
        cfg.trainImpairmentMode,splitImpairmentMode(cfg,'test'));
    if cfg.stage == 2
        fprintf(fid, 'actual offsets: *_impairments.csv; actual moments: *_impairment_stats.csv\n');
    end
    fprintf(fid, 'layout and simulation settings: dataset_info.json\n');
    clear cleanup;
end

function runSelfTests(cfg)
    previousRng = rng;
    cleanup = onCleanup(@() rng(previousRng));
    rng(cfg.seed, 'twister');
    tolerance = 1e-10;
    identityH = channelReference(cfg.txLLTF, cfg);
    assert(max(abs(identityH-1)) < tolerance, ...
        'Standard L-LTF identity-channel check failed.');

    % Check the amplitude convention against the standard WLAN demodulator.
    rawLTF = ofdmdemod(cfg.txLLTF(cfg.lltfCPLength+1:end), ...
        cfg.nFFT, 0, 0, cfg.nullFFTIndices) / cfg.fftGain;
    standardLTF = wlanLLTFDemodulate(cfg.txLLTF, cfg.channelBandwidth, 1);
    assert(max(abs(rawLTF(:)-standardLTF(:))) < tolerance, ...
        'OFDM/WLAN normalization or tone-order mismatch.');

    bits = randi([0 1], cfg.numData*cfg.numBPSCS, cfg.numDataSymbols);
    dataTarget = wlanConstellationMap(bits, cfg.numBPSCS);
    target = assembleActiveTones(dataTarget, cfg.txPilots, cfg);
    txData = modulateData(dataTarget, cfg);
    recovered = demodulateData(txData, cfg);
    assert(max(abs(recovered(:)-target(:))) < tolerance, ...
        'No-channel 52-tone OFDM constellation round trip failed.');
    packedTarget = packComplex(target);
    assert(numel(packedTarget) == cfg.nY, 'Target packing mismatch.');
    assert(cfg.nY == 104*cfg.numDataSymbols, ...
        'Expected 104 real target columns per OFDM symbol.');
    assert(isequal(target(cfg.dataIndices,:), dataTarget), ...
        'DATA insertion into active-tone target failed.');
    assert(isequal(target(cfg.pilotIndices,:), cfg.txPilots), ...
        'Pilot insertion into active-tone target failed.');
    unpacked = reshape(complex(double(packedTarget(1:cfg.nY/2)), ...
        double(packedTarget(cfg.nY/2+1:end))), ...
        cfg.numActive, cfg.numDataSymbols);
    assert(max(abs(unpacked(:)-target(:))) < 2*eps('single'), ...
        'Real/imag packing order mismatch.');

    % A received pilot must retain channel distortion, not be replaced by tx.
    gain = 0.6+0.35i;
    gained = demodulateData(gain*txData, cfg);
    gainedPilots = gained(cfg.pilotIndices,:);
    assert(max(abs(gainedPilots(:)-gain*cfg.txPilots(:))) < tolerance, ...
        'Received pilots were lost or replaced by transmitted pilots.');

    % Verify the all-tone complex-MSE and packed-real-MSE factor of two.
    probeError = reshape(1:cfg.nY/2, cfg.numActive, ...
        cfg.numDataSymbols)/cfg.nY + 0.25i;
    packedError = double(packComplex(probeError));
    complexMSE = mean(abs(probeError(:)).^2);
    realMSE = mean(packedError.^2);
    assert(abs(complexMSE-2*realMSE) < 2*eps('single'), ...
        'Complex-MSE / real-MSE scaling check failed.');

    % Verify that the time-domain DATA inside X reproduces all active tones.
    blocks = reshape(txData, cfg.nFFT+cfg.cpLength, cfg.numDataSymbols);
    useful = blocks(cfg.cpLength+1:end,:);
    % Omitting pilotidx keeps all non-null tones, an independent order check.
    fromRaw = ofdmdemod(useful(:), cfg.nFFT, 0, 0, ...
        cfg.nullFFTIndices) / cfg.fftGain;
    assert(max(abs(fromRaw(:)-target(:))) < tolerance, ...
        'Raw DATA and frequency DATA packing disagree.');

    % A deterministic short multipath channel tests LTF/DATA compatibility.
    txBurst = [cfg.txLLTF; txData];
    taps = [0.9+0.2i; 0.15-0.08i; 0.06+0.02i];
    clean = filter(taps, 1, txBurst);
    h = channelReference(clean(1:cfg.lltfLength), cfg);
    dataFreq = demodulateData(clean(cfg.lltfLength+1:end), cfg);
    equalized = bsxfun(@rdivide, dataFreq, h);
    assert(max(abs(equalized(:)-target(:))) < tolerance, ...
        'Multipath L-LTF/DATA equalization check failed.');

    inputRow = packInput(cfg.txLLTF, useful, cfg);
    assert(isequal(size(inputRow), [1 cfg.nX]), 'Input width mismatch.');
    if cfg.includeLLTF
        assert(isequal(inputRow(1:256), ...
            packComplex(cfg.txLLTF(cfg.lltfCPLength+1:end))), ...
            'L-LTF input layout changed.');
    end
    dataPart = inputRow(end-127:end);
    assert(isequal(dataPart, packComplex(useful)), ...
        'Received DATA is missing from X.');
    inputData = complex(double(dataPart(1:64)), ...
        double(dataPart(65:128))).';
    inputTones = ofdmdemod(inputData, cfg.nFFT, 0, 0, ...
        cfg.nullFFTIndices) / cfg.fftGain;
    assert(max(abs(inputTones(:)-target(:))) < 2e-6, ...
        'Saved X DATA coordinates cannot reproduce target tones.');

    % Test the only remaining table schema for both one row and several rows.
    for n = [1 3]
        channel = repmat(cfg.channelKeys(1), n, 1);
        snr_db = zeros(n,1);
        t = table(channel(:), snr_db(:), ...
            'VariableNames', {'channel','snr_db'});
        assert(height(t) == n && width(t) == 2, 'Metadata table shape failed.');
    end

    words = dec2bin((0:cfg.modulationOrder-1).', cfg.numBPSCS)-'0';
    reference = wlanConstellationMap(reshape(words.',[],1), cfg.numBPSCS);
    assert(abs(mean(abs(reference).^2)-1) < tolerance, ...
        'Unexpected constellation normalization.');
    expectedLevels = (-7:2:7).'/sqrt(42);
    assert(max(abs(sort(unique(real(reference(:))))-expectedLevels)) < tolerance, ...
        'Unexpected 64-QAM real-coordinate levels.');
    assert(max(abs(sort(unique(imag(reference(:))))-expectedLevels)) < tolerance, ...
        'Unexpected 64-QAM imaginary-coordinate levels.');
    % End-to-end label test: packed physical I/Q -> DATA -> mapper bits.
    recoveredData = unpacked(cfg.dataIndices,:);
    distances = abs(bsxfun(@minus, recoveredData(:), reference(:).')).^2;
    [~, nearest] = min(distances, [], 2);
    decodedBits = reshape(words(nearest,:).', 1, []);
    assert(isequal(decodedBits, double(bits(:).')), ...
        'BER hard-decision bit order or pilot exclusion failed.');
    [~, nearestAll] = min(abs(bsxfun(@minus, reference(:), reference(:).')).^2, [], 2);
    assert(isequal(words(nearestAll,:), words), '64-point mapping bijection failed.');
    for n = [1 3]
        probe = emptyDataset(cfg, n, true);
        if strcmp(cfg.labelMode, 'channel')
            probe.y = repmat(packComplex(h), n, 1);
            probe.tx = repmat(packedTarget, n, 1);
        else
            probe.y = repmat(packedTarget, n, 1);
        end
        probe.bits = repmat(uint8(bits(:).'), n, 1);
        verifyBERLabels(probe, cfg);
    end
    fprintf(['Self-tests: standard mapping, OFDM, pilots, X=%d, Y=104, ' ...
        'metadata shapes, MSE, multipath, BER bit round trip OK (mode=%s).\n'], cfg.nX, cfg.labelMode);
    clear cleanup;
end


function writeConstellationTable(outDir, cfg)
    % Export the actual MATLAB bit mapping, rather than guessing the bit order in the learner.
    words = dec2bin((0:cfg.modulationOrder-1).', cfg.numBPSCS)-'0';
    symbols = wlanConstellationMap(reshape(words.',[],1), cfg.numBPSCS);
    values = [real(symbols(:)), imag(symbols(:)), words];
    names = {'real','imag','b0','b1','b2','b3','b4','b5'};
    writetable(array2table(values, 'VariableNames', names), ...
        fullfile(outDir, 'qam64_mapping.csv'));
end


function verifyBERLabels(data, cfg)
    % Verify EVERY row against the actual mapper bits, for both label modes.
    n = size(data.y,1);
    assert(isequal(size(data.bits), [n cfg.nBits]), 'Invalid BER bit dimensions.');
    assert(all(data.bits(:) == 0 | data.bits(:) == 1), 'BER bits must be binary.');
    assert(cfg.numDataSymbols == 1, 'BER CSV layout requires one DATA symbol.');
    if strcmp(cfg.labelMode, 'channel')
        assert(isfield(data, 'tx') && isequal(size(data.tx), [n cfg.nY]), ...
            'BER channel mode requires a matching transmitted QAM reference.');
        reference = data.tx;
    else
        reference = data.y;
    end
    symbols = wlanConstellationMap(double(data.bits.'), cfg.numBPSCS).';
    fromTX = complex(double(reference(:,cfg.dataIndices)), ...
        double(reference(:,cfg.numActive+cfg.dataIndices)));
    assert(max(abs(symbols(:)-fromTX(:))) < 2*eps('single'), ...
        'BER transmitted-symbol / bit label mismatch.');
    if strcmp(cfg.labelMode, 'channel')
        h = complex(double(data.y(:,1:cfg.numActive)), ...
            double(data.y(:,cfg.numActive+1:end)));
        assert(all(isfinite(h(:))), 'BER channel labels must be finite.');
    end
end

function ensureDirectory(path)
    if ~isfolder(path)
        [ok,message] = mkdir(path);
        assert(ok,'Cannot create %s: %s',path,message);
    end
end

function publishDatasets(rootDir, work, folders)
    % Serialize the short directory swap. Keep full previous directories,
    % including files produced by older generators, outside the active paths.
    lock = fullfile(rootDir,'.gendata-publish');
    [ok,message,identifier] = mkdir(lock);
    assert(ok && isempty(identifier) && isempty(message), ...
        'Another dataset publication may be in progress: %s',lock);
    unlock = onCleanup(@() rmdir(lock));
    backup = '';
    moved = false(size(folders));
    installed = false(size(folders));
    try
        for k = 1:numel(folders)
            name = folders{k};
            source = fullfile(work,name);
            destination = fullfile(rootDir,name);
            assert(isfolder(source),'Missing generated dataset: %s',source);
            assert(~isfile(destination),'A file occupies the dataset path: %s',destination);
            ensureDirectory(fileparts(destination));
            if isfolder(destination)
                if isempty(backup)
                    backupRoot = fullfile(rootDir,'dataset_backups');
                    ensureDirectory(backupRoot);
                    backup = tempname(backupRoot);
                end
                previous = fullfile(backup,name);
                ensureDirectory(fileparts(previous));
                movefile(destination,previous);
                moved(k) = true;
            end
            movefile(source,destination);
            installed(k) = true;
            fprintf('[ready] %s\n',destination);
        end
    catch problem
        for k = numel(folders):-1:1
            name = folders{k};
            destination = fullfile(rootDir,name);
            if installed(k)
                movefile(destination,fullfile(work,name));
            end
            if moved(k)
                movefile(fullfile(backup,name),destination);
            end
        end
        rethrow(problem);
    end
    if any(moved)
        fprintf('[previous datasets] %s\n',backup);
    end
    clear unlock;
end

function completeFile = beginOutputFolder(outDir, markerName)
    ensureDirectory(outDir);
    completeFile = fullfile(outDir,markerName);
end

function validateConditionSeeds(cfg)
    % Account for every current split, even during a BER-only run.
    % Reject accidental overlap after changing offsets or grid sizes.
    splitOffsets = [1000000 3000000 5000000 cfg.berSeedOffset];
    grids = {cfg.snr, cfg.snr, cfg.snr, cfg.snrBER};
    seeds = [];
    for f = 1:numel(splitOffsets)
        for c = 1:numel(cfg.channels)
            for s = 1:numel(grids{f})
                seeds(end+1) = cfg.seed + splitOffsets(f) + 10000*c + 100*s; %#ok<AGROW>
            end
        end
    end
    assert(all(seeds >= 0 & seeds <= 2^32-1), 'RNG seeds must be uint32-range integers.');
    assert(numel(unique(seeds)) == numel(seeds), ...
        'Condition RNG seed collision. Change cfg.berSeedOffset or reduce grid size.');
end

function writeBERManifest(path, cfg)
    fid = fopen(path, 'w');
    assert(fid >= 0, 'Could not create BER_DATASET_COMPLETE.txt.');
    cleanup = onCleanup(@() fclose(fid));
    fprintf(fid, 'schema: ofdm_64qam_x%d_y104_%s_ber_v8\n', cfg.nX, cfg.labelMode);
    fprintf(fid, 'label mode: %s\n', cfg.labelMode);
    fprintf(fid, 'status: all requested BER channel/SNR conditions finished\n');
    fprintf(fid, 'x columns: %d; y columns: %d; bits columns: %d\n', ...
        cfg.nX, cfg.nY, cfg.nBits);
    fprintf(fid, 'rows per condition: %d\n', cfg.berPerCondition);
    fprintf(fid, 'DATA bits per condition: %.0f\n', cfg.berPerCondition*cfg.nBits);
    fprintf(fid, 'conditions: %d\n', numel(cfg.channels)*numel(cfg.snrBER));
    fprintf(fid, 'SNR grid (dB): %s\n', mat2str(cfg.snrBER));
    fprintf(fid, 'BER denominator: number of rows * 48 DATA tones * 6 bits\n');
    fprintf(fid, 'pilots excluded; uncoded mapper-input BER; CFO_norm=%g; TO=%d samples\n', ...
        cfg.currentScenario.cfoNorm,cfg.currentScenario.timingSamples);
    if strcmp(cfg.labelMode, 'channel')
        fprintf(fid, 'bit labels remapped to ber_tx and checked for every saved BER row\n');
        fprintf(fid, 'prediction order: [Re(H52), Im(H52)]; equalize FFT(X_DATA) / H\n');
        fprintf(fid, 'ber_tx is transmitted QAM (not network supervision)\n');
    else
        fprintf(fid, 'bit labels remapped to Y and checked for every saved BER row\n');
        fprintf(fid, 'prediction order: [Re(TX52), Im(TX52)]\n');
    end
    fprintf(fid, 'mapping and layout: qam64_mapping.csv, dataset_info.json\n');
    clear cleanup;
end


function fields = impairmentFields()
    fields = {'source_row','condition_seed','cfo_norm','cfo_hz','cfo_ppm', ...
        'timing_offset_samples','timing_offset_seconds','noise_var_time', ...
        'noise_var_freq','noise_var_lltf_ls','nominal_start_index', ...
        'window_start_index','diagonal_model_nmse', ...
        'timing_offset_continuous_samples','buffer_head_samples', ...
        'buffer_tail_samples','following_data_symbols'};
end

function validateImpairments(cfg)
    assert(ismember(cfg.channelTarget,{'nominal','window'}), ...
        'channelTarget must be nominal or window.');
    assert(ischar(cfg.trainImpairmentMode) && isrow(cfg.trainImpairmentMode) && ...
        any(strcmp(cfg.trainImpairmentMode,{'none','uniform','gaussian'})), ...
        'trainImpairmentMode must be none, uniform, or gaussian.');
    assert(ischar(cfg.testImpairmentMode) && isrow(cfg.testImpairmentMode) && ...
        any(strcmp(cfg.testImpairmentMode,{'none','same_as_train'})), ...
        'testImpairmentMode must be none or same_as_train.');
    for name = {'trainCFONormStd','trainTimingStdSamples'}
        validateattributes(cfg.(name{1}),{'numeric'}, ...
            {'scalar','real','nonnegative','finite'});
    end
    for name = {'headZeros','tailZeros','maxSyncOffset'}
        validateattributes(cfg.(name{1}),{'numeric'}, ...
            {'scalar','integer','nonnegative','finite'});
    end
    validateattributes(cfg.maxBufferedSamples,{'numeric'}, ...
        {'scalar','integer','positive','finite'});
    for name = {'saveLLTFSidecar','saveNominalChannel','generateRobustness','generateJoint'}
        validateattributes(cfg.(name{1}),{'logical'},{'scalar'});
    end
    assert(~cfg.generateRobustness || cfg.generateBER, ...
        'Robustness uses the held-out BER family: enable generateBER.');
    assert(~cfg.generateJoint || cfg.generateRobustness, ...
        'generateJoint requires generateRobustness.');
    validateattributes(cfg.robustPerCondition,{'numeric'}, ...
        {'scalar','integer','positive','finite','<=',cfg.berPerCondition});
    for name = {'cfoNormGrid','jointCFONormGrid'}
        v = cfg.(name{1});
        validateattributes(v,{'numeric'},{'vector','nonempty','real','finite'});
        assert(numel(unique(v))==numel(v),'Duplicate CFO levels.');
        assert(all(abs(v)<0.5),'Use |normalized CFO|<0.5 for this residual experiment.');
    end
    for name = {'timingOffsetGrid','jointTimingOffsetGrid'}
        v = cfg.(name{1});
        validateattributes(v,{'numeric'},{'vector','nonempty','integer','finite'});
        assert(numel(unique(v))==numel(v),'Duplicate timing levels.');
    end
    validateattributes(cfg.trainCFONormRange,{'numeric'},{'vector','numel',2,'real','finite'});
    validateattributes(cfg.trainTimingRange,{'numeric'},{'vector','numel',2,'integer','finite'});
    assert(cfg.trainCFONormRange(1)<=cfg.trainCFONormRange(2) && ...
        all(abs(cfg.trainCFONormRange)<0.5),'Invalid training CFO range.');
    assert(cfg.trainTimingRange(1)<=cfg.trainTimingRange(2),'Invalid training STO range.');
    % Buffer geometry is planned from actual draws instead of clipping TO.
    % Common configured sweep levels are included for exact control/sweep pairing.
    planTimingBuffer(cfg,0);
    validateattributes(cfg.impairmentSeedOffset,{'numeric'}, ...
        {'scalar','integer','nonnegative','finite'});
    assert(numel(cfg.snr)<100 && numel(cfg.snrBER)<100, ...
        'Condition seed stride supports fewer than 100 SNR levels.');
end

function first = nominalBurstStart(rx,cfg,burstLength)
    % This is explicitly a clean-reference acquisition oracle, as in V6.
    % Never realign after adding CFO/STO: that would erase the tested error.
    candidates = cfg.headZeros+1+(0:cfg.maxSyncOffset);
    assert(candidates(end)+burstLength-1<=numel(rx),'Insufficient padding.');
    metric = zeros(size(candidates));
    for q=1:numel(candidates)
        first = candidates(q);
        metric(q) = abs(cfg.txLLTF'*rx(first+(0:cfg.lltfLength-1)));
    end
    [~,q] = max(metric);
    first = candidates(q);
end

function [cfo,sto,continuousSto] = drawImpairments(cfg,stream)
    switch cfg.currentScenario.mode
        case 'none'
            cfo=0; sto=0; continuousSto=0;
        case 'fixed'
            cfo=cfg.currentScenario.cfoNorm;
            sto=cfg.currentScenario.timingSamples;
            continuousSto=sto;
        case 'uniform'
            a=cfg.trainCFONormRange;
            cfo=a(1)+(a(2)-a(1))*rand(stream,1);
            sto=randi(stream,cfg.trainTimingRange,1);
            continuousSto=sto;
        case 'gaussian'
            % Independent standard-normal draws. Means stay fixed at zero.
            % Always draw both values, including when either sigma is zero.
            cfo=cfg.trainCFONormStd*randn(stream,1);
            continuousSto=cfg.trainTimingStdSamples*randn(stream,1);
            sto=round(continuousSto);
        otherwise
            error('gendata:BadMode','Unknown impairment mode.');
    end
end

function y = applyCFO(x,cfoHz,sampleRate,n)
    % Sample-wise equivalent of a phase/frequency-offset System object.
    % Explicit n permits a shared phase origin and paired buffered cropping.
    assert(isequal(size(x),size(n)),'CFO time index dimensions differ.');
    y=x.*exp(1i*2*pi*cfoHz*n/sampleRate);
end

function token = offsetToken(value)
    if value<0, sign='m'; else, sign='p'; end
    token=[sign strrep(sprintf('%.8g',abs(value)),'.','p')];
    token=strrep(token,'-','m');
    token=strrep(token,'+','p');
end

function scenarios = robustnessScenarios(cfg)
    pairs=zeros(0,2);
    kinds={};
    for cfo=cfg.cfoNormGrid(:).'
        if cfo~=0
            pairs(end+1,:)=[cfo 0]; %#ok<AGROW>
            kinds{end+1}='cfo'; %#ok<AGROW>
        end
    end
    for sto=cfg.timingOffsetGrid(:).'
        if sto~=0
            pairs(end+1,:)=[0 sto]; %#ok<AGROW>
            kinds{end+1}='timing'; %#ok<AGROW>
        end
    end
    if cfg.generateJoint
        for cfo=cfg.jointCFONormGrid(:).'
            for sto=cfg.jointTimingOffsetGrid(:).'
                pair=[cfo sto];
                if all(pair==0) || any(all(bsxfun(@eq,pairs,pair),2)), continue; end
                pairs(end+1,:)=pair; %#ok<AGROW>
                kinds{end+1}='joint'; %#ok<AGROW>
            end
        end
    end
    scenarios=repmat(struct('name','','mode','fixed','cfoNorm',0, ...
        'timingSamples',0),size(pairs,1),1);
    for q=1:size(pairs,1)
        if strcmp(kinds{q},'cfo')
            scenarios(q).name=['cfo_' offsetToken(pairs(q,1))];
        elseif strcmp(kinds{q},'timing')
            scenarios(q).name=['timing_' offsetToken(pairs(q,2))];
        else
            scenarios(q).name=['joint_cfo_' offsetToken(pairs(q,1)) ...
                '_sto_' offsetToken(pairs(q,2))];
        end
        scenarios(q).cfoNorm=pairs(q,1);
        scenarios(q).timingSamples=pairs(q,2);
    end
    assert(numel(unique({scenarios.name}))==numel(scenarios),'Scenario name collision.');
end

function generateRobustness(cfg,berDir,benchDir)
    scenarios=robustnessScenarios(cfg);
    root=fullfile(berDir,'robustness');
    complete=beginOutputFolder(root,'ROBUSTNESS_COMPLETE.txt');
    index=repmat(struct('scenario','','relative_path','','cfo_norm',0, ...
        'cfo_hz',0,'timing_offset_samples',0,'rows_per_condition',0),numel(scenarios)+1,1);
    index(1)=struct('scenario','clean','relative_path','.', ...
        'cfo_norm',0,'cfo_hz',0,'timing_offset_samples',0, ...
        'rows_per_condition',cfg.berPerCondition);
    for q=1:numel(scenarios)
        local=cfg;
        local.currentScenario=scenarios(q);
        local.berPerCondition=cfg.robustPerCondition;
        dst=fullfile(root,scenarios(q).name);
        fprintf('[robust %d/%d] %s, CFO=%g Hz, STO=%d samples\n', ...
            q,numel(scenarios),scenarios(q).name, ...
            scenarios(q).cfoNorm*cfg.sampleRate/cfg.nFFT,scenarios(q).timingSamples);
        writeBERConditions(local,dst,benchDir);
        index(q+1)=struct('scenario',scenarios(q).name, ...
            'relative_path',['robustness/' scenarios(q).name], ...
            'cfo_norm',scenarios(q).cfoNorm, ...
            'cfo_hz',scenarios(q).cfoNorm*cfg.sampleRate/cfg.nFFT, ...
            'timing_offset_samples',scenarios(q).timingSamples, ...
            'rows_per_condition',cfg.robustPerCondition);
    end
    writetable(struct2table(index),fullfile(berDir,'robustness_index.csv'));
    fid=fopen(complete,'w');
    assert(fid>=0,'Cannot write robustness marker.');
    closer=onCleanup(@() fclose(fid));
    fprintf(fid,'status: complete\nscenarios excluding control: %d\n',numel(scenarios));
    fprintf(fid,'Pair rows by channel, SNR, condition_seed, source_row.\n');
    fprintf(fid,'Clean control uses the same first %d rows per condition.\n',cfg.robustPerCondition);
    clear closer;
end

function runImpairmentSelfTests(cfg)
    oldRng=rng;
    closer=onCleanup(@() rng(oldRng));
    rng(cfg.seed+47,'twister');
    bits=randi([0 1],cfg.nBits,1);
    symbols=wlanConstellationMap(bits,cfg.numBPSCS);
    active=assembleActiveTones(symbols,cfg.txPilots,cfg);
    tx=modulateData(symbols,cfg);
    head=40;
    taps=[0.9+0.2i;0.12-0.08i;0.03+0.01i];
    following=modulateData(wlanConstellationMap(randi([0 1],cfg.nBits,1),cfg.numBPSCS),cfg);
    wave=[complex(zeros(head,1));cfg.txLLTF;tx;following;complex(zeros(64,1))];
    clean=filter(taps,1,wave);
    first=head+1;
    nominal=channelReference(clean(first+(0:cfg.lltfLength-1)),cfg);
    burstLength=cfg.lltfLength+numel(tx);
    for delta=[-8 -4 -1 0]
        part=clean(first+delta+(0:burstLength-1));
        actual=demodulateData(part(cfg.lltfLength+1:end),cfg);
        expected=nominal.*exp(1i*2*pi*cfg.activeFrequencyIndices*delta/cfg.nFFT);
        assert(max(abs(actual./expected-active))<1e-9,'STO phase sign or crop error.');
        observed=channelReference(part(1:cfg.lltfLength),cfg);
        assert(max(abs(observed-expected))<1e-9,'LTF/DATA timing reference mismatch.');
    end
    delta=4;
    part=clean(first+delta+(0:burstLength-1));
    actual=demodulateData(part(cfg.lltfLength+1:end),cfg);
    expected=nominal.*exp(1i*2*pi*cfg.activeFrequencyIndices*delta/cfg.nFFT);
    assert(norm(actual-expected.*active)>1e-5, ...
        'Late-window test failed to create adjacent-symbol interference.');
    n=(0:numel(clean)-1).'-(first-1);
    shifted=applyCFO(clean,0.1*cfg.sampleRate/cfg.nFFT,cfg.sampleRate,n);
    restored=applyCFO(shifted,-0.1*cfg.sampleRate/cfg.nFFT,cfg.sampleRate,n);
    assert(max(abs(restored-clean))<1e-12,'CFO inversion failed.');
    assert(max(abs(abs(shifted)-abs(clean)))<1e-12,'CFO changed signal amplitude.');
    % Verify L-LTF LS equivalence and two-symbol averaging explicitly.
    demod=wlanLLTFDemodulate(cfg.txLLTF,cfg.channelBandwidth,1);
    algebraic=mean(bsxfun(@rdivide,demod,cfg.lltfReference),2);
    toolbox=wlanLLTFChannelEstimate(demod,cfg.channelBandwidth,1);
    assert(max(abs(algebraic(:)-toolbox(:)))<1e-12,'LS definition differs from WLAN toolbox.');
    % Metadata dimensions must remain valid for one-row smoke tests.
    probe=emptyDataset(cfg,1,true);
    for f=impairmentFields()
        assert(isequal(size(probe.(f{1})),[1 1]),'Impairment metadata shape error.');
    end
    fprintf('Impairment self-tests: CFO phase, STO sign, ISI, LS normalization OK.\n');
    clear closer;
end


function mode = splitImpairmentMode(cfg,tag)
    switch tag
        case {'train','val'}
            mode = cfg.trainImpairmentMode;
        case 'test'
            if strcmp(cfg.testImpairmentMode,'same_as_train')
                mode = cfg.trainImpairmentMode;
            else
                mode = 'none';
            end
        otherwise
            error('gendata:BadSplit','Unknown split: %s',tag);
    end
end

function [local,followingSymbols] = planTimingBuffer(cfg,timingSamples)
    validateattributes(timingSamples,{'numeric'}, ...
        {'vector','nonempty','real','finite','integer'});
    % A SHARED envelope makes all fixed-offset BER conditions use identical
    % waveform lengths and RNG calls, even when actual offsets differ.
    common = [0;cfg.timingOffsetGrid(:);cfg.jointTimingOffsetGrid(:)];
    if strcmp(cfg.trainImpairmentMode,'uniform') || ...
            strcmp(cfg.currentScenario.mode,'uniform')
        common = [common;cfg.trainTimingRange(:)];
    end
    allTiming = [common;timingSamples(:)];
    early = max(0,-min(allTiming));
    late = max(0,max(allTiming));
    local = cfg;
    local.headZeros = max(cfg.headZeros,early);
    local.tailZeros = max(cfg.tailZeros,cfg.maxSyncOffset);
    symbolLength = cfg.nFFT+cfg.cpLength;
    % Covers the latest allowed nominal alignment as well as the late TO.
    followingSymbols = max(1,ceil((cfg.maxSyncOffset+late)/symbolLength));
    bufferedSamples = local.headZeros+cfg.lltfLength + ...
        (cfg.numDataSymbols+followingSymbols)*symbolLength+local.tailZeros;
    assert(isfinite(bufferedSamples) && bufferedSamples<=cfg.maxBufferedSamples, ...
        ['Required receive buffer exceeds cfg.maxBufferedSamples. Reduce the ' ...
         'timing standard deviation/grid or raise the resource limit explicitly. ' ...
         'No offsets have been clipped or resampled.']);
end

function dist = impairmentDistribution(cfg,mode)
    dist.mode = mode;
    dist.draw_unit = 'one independent pair per dataset row, constant within burst';
    switch mode
        case 'gaussian'
            dist.cfo = struct('law','normal','mean_normalized',0, ...
                'std_normalized',cfg.trainCFONormStd, ...
                'std_hz',cfg.trainCFONormStd*cfg.sampleRate/cfg.nFFT, ...
                'support','all real values; no artificial truncation');
            dist.timing = struct('law','rounded normal', ...
                'continuous_mean_samples',0, ...
                'continuous_std_samples',cfg.trainTimingStdSamples, ...
                'applied_mean_samples',0, ...
                'quantization','round to nearest integer', ...
                'pmf','P[TO=m]=Phi((m+0.5)/sigma)-Phi((m-0.5)/sigma), sigma>0', ...
                'support','all integer samples; no artificial truncation');
            if cfg.trainCFONormStd==0
                dist.cfo.support = 'point mass at zero (sigma=0)';
            end
            if cfg.trainTimingStdSamples==0
                dist.timing.support = 'point mass at zero (sigma=0)';
            end
            dist.empirical_mean_policy = 'unmodified random sample; no forced recentering';
        case 'uniform'
            dist.cfo = struct('law','continuous uniform', ...
                'range_normalized',cfg.trainCFONormRange);
            dist.timing = struct('law','discrete uniform', ...
                'range_samples',cfg.trainTimingRange);
        case 'none'
            dist.cfo = struct('law','point mass','value_normalized',0);
            dist.timing = struct('law','point mass','value_samples',0);
        otherwise
            error('gendata:BadMode','Unsupported distribution: %s',mode);
    end
end

function writeImpairmentStats(outDir,prefix,suffix,data)
    names = {'cfo_norm';'cfo_hz';'timing_offset_continuous_samples'; ...
        'timing_offset_samples';'timing_offset_seconds'};
    units = {'subcarrier spacings';'Hz';'samples';'samples';'seconds'};
    count = numel(names);
    n = repmat(size(data.x,1),count,1);
    empirical_mean = zeros(count,1);
    empirical_std_population = zeros(count,1);
    minimum = zeros(count,1);
    maximum = zeros(count,1);
    for q = 1:count
        values = double(data.(names{q}));
        empirical_mean(q) = mean(values);
        empirical_std_population(q) = std(values,1);
        minimum(q) = min(values);
        maximum(q) = max(values);
    end
    stats = table(names,units,n,empirical_mean,empirical_std_population,minimum,maximum, ...
        'VariableNames',{'variable','unit','n','empirical_mean', ...
        'empirical_std_population','minimum','maximum'});
    writetable(stats,fullfile(outDir,[prefix '_impairment_stats' suffix '.csv']));
    if ~strcmp(prefix,'ber')
        fprintf('[offset stats %s] CFO_norm: mean=%g std=%g; TO: mean=%g std=%g samples\n', ...
            prefix,empirical_mean(1),empirical_std_population(1), ...
            empirical_mean(4),empirical_std_population(4));
    end
end

function runGaussianSelfTests(cfg)
    % Local streams only: these checks must not consume waveform/AWGN RNG.
    before = rng;
    probe = cfg;
    probe.currentScenario.mode = 'gaussian';
    probe.trainCFONormStd = 0.05;
    probe.trainTimingStdSamples = 2;
    stream = RandStream('mt19937ar','Seed',97131);
    referenceStream = RandStream('mt19937ar','Seed',97131);
    for q = 1:64
        [a,b,z] = drawImpairments(probe,stream);
        expectedA = probe.trainCFONormStd*randn(referenceStream,1);
        expectedZ = probe.trainTimingStdSamples*randn(referenceStream,1);
        assert(a==expectedA && z==expectedZ && b==round(expectedZ), ...
            'Gaussian scaling, draw order, or integer rounding failed.');
    end
    stream = RandStream('mt19937ar','Seed',19319);
    n = 30000;
    samples = zeros(n,3);
    for q = 1:n
        [samples(q,1),samples(q,2),samples(q,3)] = drawImpairments(probe,stream);
    end
    assert(all(samples(:,2)==round(samples(:,3))), 'TO rounding mismatch.');
    assert(abs(mean(samples(:,1)))<8*probe.trainCFONormStd/sqrt(n), ...
        'Gaussian CFO empirical mean check failed.');
    assert(abs(mean(samples(:,3)))<8*probe.trainTimingStdSamples/sqrt(n), ...
        'Gaussian latent TO empirical mean check failed.');
    assert(abs(std(samples(:,1),1)/probe.trainCFONormStd-1)<0.05 && ...
        abs(std(samples(:,3),1)/probe.trainTimingStdSamples-1)<0.05, ...
        'Gaussian standard-deviation check failed.');
    cross = mean((samples(:,1)-mean(samples(:,1))).* ...
        (samples(:,3)-mean(samples(:,3)))) / ...
        (std(samples(:,1),1)*std(samples(:,3),1));
    assert(abs(cross)<0.05, 'CFO/TO sample correlation too large.');
    % Gaussian values must be allowed beyond the former uniform limits.
    assert(any(abs(samples(:,1))>0.10) && any(abs(samples(:,3))>4), ...
        'Unexpected Gaussian clipping to uniform limits.');
    % Round-normal has a small but genuine point mass at integer TO=0.
    expectedZero = erf(0.5/(sqrt(2)*probe.trainTimingStdSamples));
    observedZero = mean(samples(:,2)==0);
    assert(abs(observedZero-expectedZero)<8*sqrt(expectedZero*(1-expectedZero)/n), ...
        'Rounded-normal TO probability check failed.');
    probe.trainCFONormStd = 0;
    probe.trainTimingStdSamples = 0;
    [a,b,z] = drawImpairments(probe,stream);
    assert(a==0 && b==0 && z==0, 'Zero standard deviation must give zero offsets.');
    % Buffer expansion must preserve the original draws, including long tails.
    delta = [-200;0;200];
    [local,following] = planTimingBuffer(probe,delta);
    symbolLength = cfg.nFFT+cfg.cpLength;
    burstLength = cfg.lltfLength+cfg.numDataSymbols*symbolLength;
    bufferLength = local.headZeros+burstLength+following*symbolLength+local.tailZeros;
    for nominalShift = [0 cfg.maxSyncOffset]
        first = local.headZeros+1+nominalShift;
        for d = delta.'
            take = first+d+(0:burstLength-1);
            assert(take(1)>=1 && take(end)<=bufferLength, 'Gaussian tail crop failed.');
            assert(take(end)<=local.headZeros+burstLength+following*symbolLength, ...
                'Late Gaussian crop reaches artificial tail zeros.');
        end
    end
    % Clean and fixed sweeps must plan the same geometry for row-paired BER.
    modes = {'none','fixed'};
    geometries = zeros(2,3);
    pairingOffsets = [0 max(cfg.timingOffsetGrid)];
    for q = 1:2
        paired = cfg;
        paired.currentScenario.mode = modes{q};
        [local,following] = planTimingBuffer(paired,pairingOffsets(q));
        geometries(q,:) = [local.headZeros local.tailZeros following];
    end
    assert(isequal(geometries(1,:),geometries(2,:)), 'Paired buffer geometry changed.');
    assert(strcmp(splitImpairmentMode(cfg,'train'),cfg.trainImpairmentMode) && ...
        strcmp(splitImpairmentMode(cfg,'val'),cfg.trainImpairmentMode), ...
        'Train/validation offset mode mismatch.');
    after = rng;
    assert(isequal(before,after), 'Local offset RNG changed the global RNG state.');
    fprintf('Gaussian self-tests: scaling, rounded TO, moments, independence, tails, buffer planning OK.\n');
end
