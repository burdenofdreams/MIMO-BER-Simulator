% Mohammad Ossama 202201025
% Ammar Ahmed
% Abdulrahman Amr
%
% PROJECT 2: Multiple Antenna Transmission Simulator
% Modes covered (all QPSK, flat Rayleigh fading, Monte Carlo BER):
%   Mode 1 - SISO baseline            (1 Tx, 1 Rx)
%   Mode 2 - SIMO w/ SC or MRC        (1 Tx, 2 Rx)
%   Mode 3 - MISO Alamouti            (2 Tx, 1 Rx)
%   Mode 4 - MIMO Spatial Mux MMSE    (2 Tx, 2 Rx)
%
% One integrated framework: channel, modulation, BER blocks are reused across modes.

rng('default');     % Fixed seed for reproducible, fair comparison across curves

%% Initialization
clc;
clear all;
close all;

%% Simulation Parameters
EbNo_range = 0:2:30;          % Eb/No sweep (dB), x-axis of BER plot
NumberFramesPerSNR = 2e4;     % Monte Carlo frames per SNR point (more = smoother BER)
ModulationOrder = 4;          % QPSK: 2 bits/symbol
ChannelType = 1;              % 1 = Rayleigh, 2 = Rician
K = 1;                        % Rician K-factor (only used if ChannelType = 2)
NumSymbolsPerFrame = 100;     % Base symbol count per frame (same across modes for fair comparison)

% Each row defines one BER curve:
%   Modes          : system mode (1=SISO, 2=SIMO, 3=MISO Alamouti, 4=MIMO)
%   CombiningModes : 0=N/A, 1=Selection Combining, 2=Maximum Ratio Combining
Modes          = [1  2  2  3  4];
CombiningModes = [0  1  2  0  0];
CurveNames     = {'SISO Baseline', ...
                  'SIMO Selection Combining', ...
                  'SIMO Maximum Ratio Combining', ...
                  'MISO Alamouti', ...
                  'MIMO Spatial Multiplexing MMSE'};

All_BER = cell(1, length(Modes));  % Store BER vector for each curve

%% Main Loop: one iteration per curve
for case_index = 1:length(Modes)

    Mode      = Modes(case_index);
    combining = CombiningModes(case_index);

    % Set antenna counts based on mode
    if Mode == 1
        NumberTxAntennas = 1;  NumberRxAntennas = 1;
    elseif Mode == 2
        NumberTxAntennas = 1;  NumberRxAntennas = 2;
    elseif Mode == 3
        NumberTxAntennas = 2;  NumberRxAntennas = 1;
    elseif Mode == 4
        NumberTxAntennas = 2;  NumberRxAntennas = 2;
    end

    % Symbol count per frame varies by mode so that total bits-per-frame
    % stays proportional and the Monte Carlo budget is fair:
    %   Alamouti: 2 symbols transmitted per block (2 time slots, 2 Tx antennas)
    %   MIMO 2x2: 2 streams sent simultaneously per channel use
    if Mode == 1 || Mode == 2
        NumberSymbolsPerFrame = NumSymbolsPerFrame;
    elseif Mode == 3 || Mode == 4
        NumberSymbolsPerFrame = 2 * NumSymbolsPerFrame;
    end
    NumberBitsPerFrame = NumberSymbolsPerFrame * log2(ModulationOrder);

    %% BER Loop over SNR
    BER = [];
    fprintf('\nRunning: %s\n', CurveNames{case_index});

    for EbNo = EbNo_range
        EbNo_linear = 10^(EbNo/10);

        % Eb for non-normalized QPSK constellation (min distance = 2):
        %   Es = (M-1)/6 * d_min^2  →  Eb = Es / log2(M)
        % This sets the reference energy per bit consistent with the
        % standard (non-unit-power) qammod output used here.
        min_distance_constallation = 2;
        EnergyPerBit = (ModulationOrder-1)*min_distance_constallation^2 / (6*log2(ModulationOrder));

        % N0 = Eb / (Eb/N0): one-sided noise PSD
        No = EnergyPerBit / EbNo_linear;

        sum_prob_error = 0;

        for frame = 1:NumberFramesPerSNR

            % Fresh random bits each frame
            Bits    = randi([0 1], NumberBitsPerFrame, 1);
            Symbols = qammod(Bits, ModulationOrder, 'InputType', 'Bit');  % column vector of QAM symbols

            % Independent flat-fading channel per frame (block fading model)
            channel = generate_fading_channel(Mode, ChannelType, K, NumberRxAntennas, NumberTxAntennas);

            %% Transmission + Channel + AWGN noise

            if Mode == 1
                % --- SISO:  y = h·s + n ---
                % Scalar h multiplies the entire symbol vector
                TxSignal = Symbols;
                Noise = sqrt(No/2) * (randn(NumSymbolsPerFrame,1) + 1i*randn(NumSymbolsPerFrame,1));
                ReceivedSignal = channel*TxSignal + Noise;   % [Ns x 1]

            elseif Mode == 2
                % --- SIMO:  y_j = h_j·s + n_j  for j = 1..Nr ---
                % Each receive antenna sees the same transmitted symbol scaled
                % by its own channel coefficient h_j.
                % TxSignal [Ns x 1] * channel [1 x Nr] = ReceivedSignal [Ns x Nr]
                TxSignal = Symbols;
                Noise = sqrt(No/2) * (randn(NumSymbolsPerFrame, NumberRxAntennas) + 1i*randn(NumSymbolsPerFrame, NumberRxAntennas));
                ReceivedSignal = TxSignal*channel + Noise;   % [Ns x Nr]

            elseif Mode == 3
                % --- MISO Alamouti 2x1 ---
                % Transmits symbol pairs [s1; s2] over 2 consecutive time slots.
                % Alamouti space-time block code (STBC) achieves diversity order 2
                % (same as 2-branch MRC) with no CSI at the transmitter.
                % Tx power normalized by 1/sqrt(Nt) so total radiated power = Es.
                SymPairs = reshape(Symbols, 2, NumSymbolsPerFrame);     % [2 x Ns]: col = [s1; s2]
                [Tx1, Tx2] = alamouti_encode(SymPairs);                 % STBC encoding
                Tx1 = Tx1 / sqrt(NumberTxAntennas);
                Tx2 = Tx2 / sqrt(NumberTxAntennas);
                h1 = channel(1);  h2 = channel(2);
                Noise = sqrt(No/2) * (randn(2, NumSymbolsPerFrame) + 1i*randn(2, NumSymbolsPerFrame));
                % Received at single Rx antenna across 2 time slots:
                %   y1 = h1*s1  + h2*s2  + n1
                %   y2 = h1*(-conj(s2)) + h2*(conj(s1)) + n2
                ReceivedSignal = h1*Tx1 + h2*Tx2 + Noise;              % [2 x Ns]

            elseif Mode == 4
                % --- MIMO 2x2 Spatial Multiplexing ---
                % Two independent data streams sent simultaneously from 2 Tx antennas.
                % This doubles spectral efficiency (no redundancy, unlike Alamouti).
                % y = (1/sqrt(Nt)) * H * s + n,   H is [Nr x Nt]
                TxSignal = reshape(Symbols, NumberTxAntennas, NumSymbolsPerFrame);  % [Nt x Ns]
                TxSignal = TxSignal / sqrt(NumberTxAntennas);   % power normalization
                Noise = sqrt(No/2) * (randn(NumberRxAntennas, NumSymbolsPerFrame) + 1i*randn(NumberRxAntennas, NumSymbolsPerFrame));
                ReceivedSignal = channel*TxSignal + Noise;       % [Nr x Ns]
            end

            %% Equalization / Combining
            % MMSE regularization = Nt / (SNR_per_stream):
            %   After 1/sqrt(Nt) Tx normalization, per-stream SNR = EbNo * log2(M) / Nt
            %   So noise term in MMSE = Nt / (EbNo_linear * log2(M))
            MMSE_NoiseTerm = NumberTxAntennas / (EbNo_linear * log2(ModulationOrder));
            ReceivedSignal_equalized = equalize_and_combine(ReceivedSignal, channel, Mode, combining, MMSE_NoiseTerm, NumberTxAntennas);

            %% Demodulation and BER
            ReceivedBits = qamdemod(ReceivedSignal_equalized(:), ModulationOrder, 'OutputType', 'bit');
            prob_error_frame = sum(Bits ~= ReceivedBits) / NumberBitsPerFrame;
            sum_prob_error   = sum_prob_error + prob_error_frame;
        end

        BER = [BER sum_prob_error/NumberFramesPerSNR];
        fprintf('  Eb/No = %2d dB, BER = %.3e\n', EbNo, BER(end));
    end

    All_BER{case_index} = BER;

    %% Individual BER Plot per mode
    figure;
    semilogy(EbNo_range, BER, 'linewidth', 2, 'marker', 'o');
    xlabel('Eb/No (dB)');  ylabel('BER');
    title(['BER Curve - ' CurveNames{case_index}]);
    legend(CurveNames{case_index});
    hold on;  grid on;
end

%% SIMO SC vs MRC Overlay Plot (required by 2B)
figure;
semilogy(EbNo_range, All_BER{2}, 'r-s', 'LineWidth', 2);  hold on;
semilogy(EbNo_range, All_BER{3}, 'g-d', 'LineWidth', 2);
xlabel('Eb/No (dB)');  ylabel('BER');
title('SIMO 1x2: Selection Combining vs Maximum Ratio Combining');
legend('Selection Combining (SC)', 'Maximum Ratio Combining (MRC)');
grid on;

%% Final Comparison Plot (all 5 curves together)
figure;
semilogy(EbNo_range, All_BER{1}, 'b-o', 'LineWidth', 2);  hold on;
semilogy(EbNo_range, All_BER{2}, 'r-s', 'LineWidth', 2);
semilogy(EbNo_range, All_BER{3}, 'g-d', 'LineWidth', 2);
semilogy(EbNo_range, All_BER{4}, 'm-^', 'LineWidth', 2);
semilogy(EbNo_range, All_BER{5}, 'k-*', 'LineWidth', 2);
xlabel('Eb/No (dB)');  ylabel('BER');
title('Final BER Comparison of Multiple Antenna Systems');
legend('SISO Baseline', '1x2 SIMO SC', '1x2 SIMO MRC', '2x1 MISO Alamouti', '2x2 MIMO Spatial Mux MMSE');
grid on;


%% ========================================================================
%%  FUNCTIONS
%% ========================================================================

function H = generate_fading_channel(Mode, ChannelType, K, Nr, Nt)
% Generates a flat-fading channel matrix/vector for the given mode.
%
% Rayleigh: h ~ CN(0,1) → each component is N(0, 1/2) + j*N(0, 1/2)
%           Models environments with no dominant LOS path (many equal paths)
% Rician:   adds a deterministic LOS component of magnitude sqrt(K/(K+1));
%           K=0 → Rayleigh, K→∞ → AWGN (no fading)

    if ChannelType == 1         % Rayleigh
        mu    = 0;
        sigma = 1/sqrt(2);      % variance per real/imag component → total var = 1
    elseif ChannelType == 2     % Rician
        mu    = sqrt(K/(K+1));          % LOS amplitude
        sigma = 1/sqrt(2*(K+1));        % scatter component std dev
    end

    if Mode == 1
        H = mu + sigma*(randn + 1i*randn);              % scalar [1x1]
    elseif Mode == 2
        H = mu + sigma*(randn(1,Nr) + 1j*randn(1,Nr)); % row vector [1xNr]
    elseif Mode == 3
        H = mu + sigma*(randn(1,2)  + 1i*randn(1,2));  % [h1, h2] for 2 Tx
    elseif Mode == 4
        H = mu + sigma*(randn(Nr,Nt)+ 1i*randn(Nr,Nt));% matrix [NrxNt]
    end
end


function [Tx1, Tx2] = alamouti_encode(SymPairs)
% Alamouti Space-Time Block Code (STBC) for 2 Tx antennas over 2 time slots.
%
% Given symbol pair [s1; s2], the transmitted matrix S is:
%   Antenna 1: [ s1,  -s2* ]      (time slot 1 then 2)
%   Antenna 2: [ s2,   s1* ]
%
% Input:  SymPairs [2 x N], each column is [s1; s2] for one block
% Output: Tx1, Tx2 [2 x N], each row is a time slot
%   Tx1(1,:) = s1  (Ant1 slot1),  Tx1(2,:) = -conj(s2) (Ant1 slot2)
%   Tx2(1,:) = s2  (Ant2 slot1),  Tx2(2,:) =  conj(s1) (Ant2 slot2)
%
% Key property: after matched-filter combining at the receiver, s1 and s2
% are decoupled and each sees a combined SNR of (|h1|^2 + |h2|^2)*SNR → diversity 2.

    s1 = SymPairs(1,:);
    s2 = SymPairs(2,:);
    Tx1 = [s1;  -conj(s2)];
    Tx2 = [s2;   conj(s1)];
end


function ReceivedSignal_equalized = equalize_and_combine(ReceivedSignal, H, Mode, combining, MMSE_NoiseTerm, Nt)
% Equalizes / combines the received signal depending on the antenna mode.

    if Mode == 1
        % --- SISO Zero-Forcing: divide by scalar h ---
        % Completely removes channel distortion (exact inverse filter)
        ReceivedSignal_equalized = ReceivedSignal / H;

    elseif Mode == 2
        if combining == 1
            % --- Selection Combining (SC) ---
            % Pick the single receive antenna with the highest |h_j|^2 (SNR).
            % Simple but suboptimal — wastes the other antenna's received signal.
            [~, max_antenna] = max(abs(H));
            ReceivedSignal_equalized = ReceivedSignal(:, max_antenna) / H(max_antenna);

        elseif combining == 2
            % --- Maximum Ratio Combining (MRC) ---
            % Coherently weight each antenna by conj(h_j) / sum(|h_j|^2).
            % This is the optimal linear combiner — maximizes output SNR.
            % Output SNR = sum(|h_j|^2) * SNR_per_antenna (diversity gain Nd = Nr).
            weight_matrix = conj(H) ./ sum(abs(H).^2);     % [1 x Nr]
            Received_weighted = ReceivedSignal .* weight_matrix; % [Ns x Nr]
            ReceivedSignal_equalized = sum(Received_weighted, 2);% [Ns x 1]
        end

    elseif Mode == 3
        % --- Alamouti Decoder (matched-filter combiner) ---
        % From the 2 received samples y1 (slot 1) and y2 (slot 2):
        %   y1 = h1*s1 + h2*s2 + n1
        %   y2 = h1*(-s2*) + h2*(s1*) + n2
        % Combining rule (conjugate + weight):
        %   ŝ1 = (h1*·y1 + h2·y2*) / (|h1|^2 + |h2|^2)
        %   ŝ2 = (h2*·y1 - h1·y2*) / (|h1|^2 + |h2|^2)
        % This decouples s1 and s2 while achieving diversity order 2.
        h1 = H(1);  h2 = H(2);
        y1 = ReceivedSignal(1,:);
        y2 = ReceivedSignal(2,:);
        mag_sq = abs(h1)^2 + abs(h2)^2;    % combined channel power

        s1_hat = (conj(h1)*y1 + h2*conj(y2)) / mag_sq;
        s2_hat = (conj(h2)*y1 - h1*conj(y2)) / mag_sq;

        % Undo the 1/sqrt(Nt) Tx power normalization applied before transmission
        s1_hat = s1_hat * sqrt(Nt);
        s2_hat = s2_hat * sqrt(Nt);

        % Interleave decoded pairs back to the original serial symbol order
        N = size(ReceivedSignal, 2);
        ReceivedSignal_equalized = reshape([s1_hat; s2_hat], 2*N, 1);

    elseif Mode == 4
        % --- MIMO MMSE Receiver ---
        % ZF solution would be: W = H^† = (H'H)^{-1}H'  (pseudo-inverse)
        %   Problem: ZF amplifies noise badly when H columns are nearly parallel.
        % MMSE adds a regularization term (noise-to-signal ratio * I) that
        % trades off residual ISI against noise amplification:
        %   W = (H'H + (Nt/SNR)*I)^{-1} * H'
        % As SNR→∞, MMSE→ZF. At low SNR, MMSE is much better than ZF.
        W = (H'*H + MMSE_NoiseTerm*eye(Nt)) \ H';  % [Nt x Nr]
        Estimated = W * ReceivedSignal;              % [Nt x Ns]: one stream per row

        % Undo the 1/sqrt(Nt) Tx normalization
        Estimated = Estimated * sqrt(Nt);

        % Serialize: [s1_stream1, s1_stream2, s2_stream1, ...] → column vector
        ReceivedSignal_equalized = Estimated(:);
    end
end