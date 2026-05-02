import os
import numpy as np
import h5py
from time import localtime, strftime, time


from argparse import ArgumentParser
from configparser import ConfigParser
from scipy.signal import butter, iirnotch

from axopy.experiment import Experiment
from axopy.task import Task
from axopy import util
import time

from axopy.pipeline import (Windower, Pipeline, Filter,
                            FeatureExtractor, Ensure2D, Block)
from graphics import CalibWidget
from axopy.features import MeanAbsoluteValue
from axopy import timing

import dynamixel_sdk as dynamixel

import socket

import serial
import threading
import struct

import zmq, json

class Normalize(Block):
    def process(self, data):
        data_norm = (data - c_min)/(c_max-c_min)
        # print(data)
        #print(c_min)
        #print(c_max)
        data_norm[data_norm < 0] = 0.0
        return data_norm

class _BaseTask(Task):
    """Base experimental task.

    Implements the processing pipeline, the daqstream and the trial counter.
    """
    def __init__(self):
        super(_BaseTask, self).__init__()
        self.pipeline = self.make_pipeline()

    def make_pipeline(self):
        b,a = butter(FILTER_ORDER,
                      (LOWCUT / S_RATE / 2., HIGHCUT / S_RATE / 2.),
                      'bandpass')
        d,c = iirnotch(50, 35, fs=S_RATE)
        pipeline = Pipeline([
            Windower(int(S_RATE * WIN_SIZE)),
            Filter(d, a=c),
            Filter(b, a=a,
                   overlap=(int(S_RATE * WIN_SIZE) -
                            int(S_RATE * READ_LENGTH))),
            FeatureExtractor([('MAV', MeanAbsoluteValue())],
                             n_channels),
            Ensure2D(orientation='row'),
            Normalize()
        ])

        print('Pipeline ok...')
        return pipeline

    def prepare_daq(self, daqstream):
        self.daqstream = daqstream
        self.daqstream.start()

    def key_press(self, key):
        super(_BaseTask, self).key_press(key)
        if key == util.key_escape:
            self.finish()

    def finish(self):
        self.daqstream.stop()
        self.finished.emit()

class DataCollection(_BaseTask):
    """Data collection task for callibration of the system.

    Collects minimum and maximum values for interface. Raw EMG activity is
    shown on screeen. Experimenter decides through key presses when muscles
    at rest and when they represent full activity.
    """
    def __init__(self):
        super(DataCollection, self).__init__()
        (self.pipeline_raw, self.pipeline_calib) = self.make_pipeline_calib()

    def make_pipeline_calib(self):
        print('Pipeline calib ok...')
        b,a = butter(FILTER_ORDER,
                      (LOWCUT / S_RATE / 2., HIGHCUT / S_RATE / 2.),
                      'bandpass')
        d,c = iirnotch(50, 35, fs=S_RATE)
        pipeline_raw = Pipeline([
            Windower(int(S_RATE * WIN_SIZE_CALIB)),
            Filter(d, a=c),
            Filter(b, a=a,
                   overlap=(int(S_RATE * WIN_SIZE_CALIB) -
                            int(S_RATE * READ_LENGTH))),
            Ensure2D(orientation='col')
        ])

        pipeline_calib = Pipeline([
            Windower(int(S_RATE * WIN_SIZE)),
            Filter(d, a=c),
            Filter(b, a=a,
                   overlap=(int(S_RATE * WIN_SIZE) -
                            int(S_RATE * READ_LENGTH))),
            FeatureExtractor([('MAV', MeanAbsoluteValue())],
                    n_channels),
            Ensure2D(orientation='col'),
            Windower(int((1/READ_LENGTH) * WIN_SIZE_CALIB)),
        ])

        return pipeline_raw, pipeline_calib

    def prepare_design(self, design): 
        for b in range(N_BLOCKS):
            block = design.add_block()
            for t in range(N_TRIALS):
                block.add_trial()


    def prepare_graphics(self, container):
        self.scope = CalibWidget(channel_names, c_min, c_max, c_std, c_select, channels_task)

    def prepare_storage(self, storage):
        time = strftime('%Y%m%d%H%M%S', localtime())
        self.writer = storage.create_task('calibration' + '_' + time)
        self.data_dir = os.path.join(os.path.dirname(
                            os.path.realpath(__file__)),
                            'data')
        
        # Save Config File
        block_savedir = os.path.join(self.data_dir, exp.subject, 
                    'calibration' + '_' + time)
        config = ConfigParser()
        config.read(CONFIG)
        with open(block_savedir+"\\config.ini", 'w') as f:
            config.write(f)
        

    def run_trial(self, trial):
        # saving data
        trial.add_array('data_raw', stack_axis=1)
        trial.add_array('data_proc', stack_axis=1)
        trial.add_array('c_min', stack_axis=1)
        trial.add_array('c_max', stack_axis=1)
        trial.add_array('c_std', stack_axis=1)
        trial.add_array('c_select', stack_axis=1)

        self.pipeline.clear()
        self.connect(self.daqstream.updated, self.update)

    def update(self, data):
        if self.pipeline_raw is not None:
            data_raw = self.pipeline_raw.process(data)
        if self.pipeline is not None:
            data_proc = self.pipeline.process(data)
        if self.pipeline_calib is not None:
            data_calib = self.pipeline_calib.process(data)
        self.scope.plot(data_raw, data_proc, data_calib)
        # Update Arrays
        self.trial.arrays['data_raw'].stack(data)
        self.trial.arrays['data_proc'].stack(data_proc)

    def key_press(self, key):
        super(_BaseTask, self).key_press(key)
        if key == util.key_escape:
            self.finish()

    def finish(self):
        self.trial.arrays['c_min'].stack(c_min)
        self.trial.arrays['c_max'].stack(c_max)
        self.trial.arrays['c_std'].stack(c_std)
        self.trial.arrays['c_select'].stack(c_select)
        self.writer.write(self.trial)
        self.disconnect(self.daqstream.updated, self.update)
        self.daqstream.stop()
        self.finished.emit()

class RealTimeControl(_BaseTask):
    """Real time abstract control
    """
    class LatestSerial:
        def __init__(self, port, baud=115200):
            self.ser = serial.Serial(port, baud, timeout=None)
            time.sleep(2)
            self.ser.reset_input_buffer()
            self.FRAME_SIZE = 2
            self.latest = None
            self._stop = False
            self.t = threading.Thread(target=self._reader, daemon=True)
            self.t.start()

        def _reader(self):
            while not self._stop:
                while self.ser.in_waiting:
                    line = self.ser.read(self.FRAME_SIZE)
                    if not line:
                        break
                    try:
                        self.latest = struct.unpack("<H", line)[0]
                    except ValueError:
                        pass
                time.sleep(0.001)

        def close(self):
            self._stop = True
            self.t.join(timeout=1)
            self.ser.close()

    def __init__(self):
        super(RealTimeControl, self).__init__()
        self.advance_block_key = util.key_return
       #  self.checkforBT()
        self.prepare_dynamixel()
        self.prepare_socket()
       # self.prepare_feedback()
       # self.prepare_stimulator()

    def checkforBT(self):
        HOST = "127.0.0.1"
        PORT = 8999

        self.s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)

        self.s.bind((HOST, PORT))
        self.s.listen(1)
        self.conn, self.adr = self.s.accept()
        print(f"Connected by {self.adr}")
        data = []
        while data != b'BT Good':
            data = self.conn.recv(1024)
            print(data)
        print("Connection established!")

    def prepare_socket(self):
        self.ctx = zmq.Context()
        self.pub = self.ctx.socket(zmq.PUB)
        self.pub.bind("tcp://127.0.0.1:8999")

    def amp_msg(self, param):
        message = bytearray(">CC;", encoding='ascii') + bytearray(int(param).to_bytes(1, byteorder="big")) + bytearray("<", encoding='ascii')
        return message
    
    def pw_msg(self, param):
        message = bytearray(">PW;", encoding='ascii') + bytearray(int(param).to_bytes(2, byteorder="big")) + bytearray("<", encoding='ascii')
        return message

    def freq_msg(self, param):
        message = bytearray(">SF;", encoding='ascii') + bytearray(int(param).to_bytes(2, byteorder="big")) + bytearray("<", encoding='ascii')
        return message
    
    def pwAll_msg(self, param):
        param_conv = bytearray(np.array(param, dtype = '>i2').tobytes())
        message = bytearray(">SW;", encoding='ascii') + param_conv + bytearray("<", encoding='ascii')
        return message
    
    def ampAll_msg(self, param):
        param_conv = bytearray(np.array(param, dtype = '>i1').tobytes())
        message = bytearray(">SC;", encoding='ascii') + param_conv + bytearray("<", encoding='ascii')
        return message

    def chanToggle_msg(self, param):
        message = bytearray(">SA;", encoding='ascii') + bytearray(int(param).to_bytes(1, byteorder="big")) + bytearray("<", encoding='ascii')
        return message
    
    def anodeToggle_msg(self, param):
        message = bytearray(">AN;", encoding='ascii') + bytearray(int(param).to_bytes(1, byteorder="big")) + bytearray("<", encoding='ascii')
        return message

    def prepare_stimulator(self):
        self.conn.sendto(self.amp_msg(0), self.adr)
        time.sleep(0.15)
        self.conn.sendto(self.freq_msg(self.freq), self.adr)
        time.sleep(0.15)
        self.conn.sendto(self.pw_msg(self.pw), self.adr)
        time.sleep(0.15)
        self.conn.sendto(self.anodeToggle_msg(0b01), self.adr)
        time.sleep(0.15)
        self.conn.sendto(self.chanToggle_msg(0b00000001), self.adr)
        time.sleep(0.15)
        self.conn.sendto(">S<".encode(), self.adr)
    

    def prepare_feedback(self):
        self.ls = self.LatestSerial("COM6", 115200)

        self.feedbackID = -1
        self.feedbackID_prev = -1
        self.safetycounter = 0

        self.DR20 = self.minAmp1 + (0.2*(self.maxAmp1 - self.minAmp1))

        self.stimrange = np.round([0, self.DR20, self.DR20 + 3*self.jnd1, self.DR20 + 6*self.jnd1, self.DR20 + 9*self.jnd1], 1)* 10

        print(self.stimrange)

        self.stimarray = np.empty((2, 1), dtype=float)

        self.feedback_gated = 0

    def feedback_update(self, feedbackID):
            match feedbackID:
                case -1:
                    return self.stimrange[0]
                case 0:
                    return self.stimrange[1]
                case 1:
                    return self.stimrange[2]
                case 2:
                    return self.stimrange[3]
                case 3:
                    return self.stimrange[4]
        
    def prepare_dynamixel(self):
        cp2 = ConfigParser()
        cp2.read(os.path.join(os.path.dirname(os.path.realpath(__file__)),'config.ini'))
        DEV_ADDRESS = cp2.get('arm', 'dev_address')
        BAUD = cp2.getint('arm', 'baud')

        self.minAmp1 = cp2.getfloat('stimulation', 'minamp')
        self.maxAmp1 = cp2.getfloat('stimulation', 'maxamp')
        self.freq = cp2.getint('stimulation', 'freq')
        self.pw = cp2.getint('stimulation', 'pw')
        self.jnd1 = cp2.getfloat('stimulation', 'jnd')
        self.readlength = cp2.getfloat('hardware', 'read_length')

        self.portHandler = dynamixel.PortHandler(DEV_ADDRESS)
        self.packetHandler = dynamixel.PacketHandler(1.0)
        self.portHandler.openPort()
        self.portHandler.setBaudRate(BAUD)
        self.packetHandler.write2ByteTxRx(self.portHandler, 1, 32, 200)
        time.sleep(0.1)
        self.packetHandler.write2ByteTxRx(self.portHandler, 1, 34, 700)

    def prepare_design(self, design):
        block1 = design.add_block()
        block1.add_trial()

    def run_trial(self, trial):
        print("Start")
        self.packetHandler.write1ByteTxRx(self.portHandler, 1, 24, 1)          # Turn torque ON
        self.vCmd = 0
        self.DT = 1/100
        self.VMAX = 800
        self.AMAX = 1000
        self.speedMod = 0.05 / self.readlength
        self.safetycounter = 0
        self.feedbackID = -1
        self.feedbackID_prev = -1
        self.goalPos = self.packetHandler.read2ByteTxRx(self.portHandler, 1, 36)[0]          
        self.next_t = time.perf_counter()
        self.timerDelay = timing.Timer(1)
        self.connect(self.daqstream.updated, self.update)
    
    def update(self, data):
        start_ns = time.monotonic_ns()
        self.safetycounter= self.safetycounter + 1
        # self.FSR = self.ls.latest
        #if self.FSR < 10:
        #    self.feedbackID = -1
        #elif self.FSR > 200:
        #    self.feedbackID = 3
        #else:
        #    self.feedbackID = self.FSR // 50

        #if (self.feedbackID != self.feedbackID_prev) or (self.safetycounter >= 10):
        #    self.safetycounter = 0
        #    self.conn.sendto(self.amp_msg(self.feedback_update(self.feedbackID)), self.adr)
        #    self.feedbackID_prev = self.feedbackID

        self.data_proc = self.pipeline.process(data)[0]
        self.ctrlVal_proto = np.max(self.data_proc)
        if self.ctrlVal_proto > 0.10:
            self.ctrlVal = self.ctrlVal_proto
        else:
            self.ctrlVal = 0
        self.sideChoose = np.argmax(self.data_proc)
        if (self.sideChoose == 1):
            self.side = -1
        elif(self.sideChoose == 0):
            self.side = 1

        now = time.perf_counter()
        if now < self.next_t:
            time.sleep(self.next_t - now)
            now = time.perf_counter()
        self.next_t += self.DT
        
        vTarget = self.ctrlVal*self.VMAX*self.side*self.speedMod
        
        dv = (vTarget - self.vCmd)
        self.vCmd += dv

        self.goalPos += self.vCmd * self.DT

        if self.goalPos <= 1350:
            self.goalPos = 1350
        elif self.goalPos >= 2025:
            self.goalPos = 2025
        
        self.packetHandler.write2ByteTxOnly(self.portHandler, 1, 30, int(self.goalPos))

        self.msg = {"type": "ARM", "pos": self.goalPos, "emgProc": self.data_proc.tolist(), "t_ns": time.monotonic()}
        self.pub.send_json(self.msg)
        

    def finish(self):
        self.packetHandler.write2ByteTxRx(self.portHandler, 1, 8, 2025)         
        self.packetHandler.write2ByteTxRx(self.portHandler, 1, 6, 1350)          
        self.packetHandler.write1ByteTxRx(self.portHandler, 1, 24, 0)          # Turn torque OFF
        self.packetHandler.write2ByteTxOnly(self.portHandler, 1, 32, 0)
        # self.ls.close()
        #self.conn.sendto(">R<".encode(), self.adr)
        time.sleep(0.2)
        #self.conn.sendto("Exit".encode(), self.adr)
        self.daqstream.stop()
        self.finished.emit()
        self.portHandler.closePort()

    def key_press(self, key):
        if key == util.key_escape:
            self.finish()
        else:
            super().key_press(key)
    

if __name__ == '__main__':
    parser = ArgumentParser()
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument('--train', action='store_true')
    task.add_argument('--test', action='store_true')
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--trigno', action='store_true')
    source.add_argument('--myo', action='store_true')
    source.add_argument('--noise', action='store_true')
    source.add_argument('--quattro', action='store_true')
    args = parser.parse_args()

    CONFIG = 'config.ini'
    cp = ConfigParser()
    cp.read(os.path.join(os.path.dirname(os.path.realpath(__file__)),
                         'config.ini'))
    
    SUBJECT = cp.get('general', 'subject_name')
    READ_LENGTH = cp.getfloat('hardware', 'read_length')
    CHANNELS = list(map(int, (cp.get('hardware', 'channels').split(','))))
    n_channels = len(CHANNELS)
    WIN_SIZE = cp.getfloat('processing', 'win_size')
    LOWCUT = cp.getfloat('processing', 'lowcut')
    HIGHCUT = cp.getfloat('processing', 'highcut')
    FILTER_ORDER = cp.getfloat('processing', 'filter_order')
    NUM_TARGETS = cp.getint('experiment', 'targets')
    WHICHFIRST = cp.getint('experiment', 'whichfirst')
    channels_task = cp.getint('control', 'channels_task')

    if args.trigno:
        from pytrigno import TrignoEMG
        S_RATE = 2000.
        dev = TrignoEMG(channels=CHANNELS, zero_based=False,
                        samples_per_read=int(S_RATE * READ_LENGTH))
    if args.myo:
        import myo
        from pydaqs.myo import MyoEMG
        # CHANNELS = list(range(1,9))   # could decide to only use 2
        S_RATE = 200.
        if READ_LENGTH != 0.03:
            READ_LENGTH = 0.03
        if HIGHCUT > 100:
            # due to low sampling rate, code won't work if highcut filter is too high
            HIGHCUT = 100
        if FILTER_ORDER != 3:
            FILTER_ORDER = 3
        if CHANNELS != [4,8]:
            CHANNELS = [4,8]
        myo.init(
            sdk_path=r'C:\Users\Felix\Documents\GitHub\electrotactile-feedback\Project 3 - Bypass CogLoad\myo-sdk-win-0.9.0')
        dev = MyoEMG(channels=CHANNELS, zero_based=False,
                     samples_per_read=int(S_RATE * READ_LENGTH))
   
    exp = Experiment(daq=dev, subject=SUBJECT, allow_overwrite=False)

    if args.train:
        N_TRIALS = cp.getint('calibration', 'n_trials')
        N_BLOCKS = cp.getint('calibration', 'n_blocks')

        WIN_SIZE_CALIB = cp.getfloat('calibration', 'win_size')
        channel_names = ['EMG ' + str(i) for i in range(1, n_channels+1)]
        c_min = np.zeros(n_channels)
        c_max = np.ones(n_channels)
        c_std = np.zeros(n_channels)
        c_select = np.full(n_channels, np.nan)

        # download existing calibration info
        use_previous_calib = cp.getint('calibration', 'use_previous_calib')
        root_subject = os.path.join(os.path.dirname(os.path.realpath(__file__)),'data', exp.subject)
        if os.path.exists(root_subject) & use_previous_calib:
            subfolders = [f.path for f in os.scandir(root_subject) 
                                if f.is_dir()]
            if subfolders:
                calib_ind = np.array([])
                for i in range(len(subfolders)):
                    # check if existing calib & if there's data
                    if 'calibration_20' in subfolders[i]:
                        if len(os.listdir(subfolders[i])):
                            calib_ind = np.append(calib_ind, i)
                print(calib_ind)
                if calib_ind.size != 0:
                    last_calib = subfolders[int(calib_ind[-1:])]

                    f = h5py.File([last_calib + '\\c_min.hdf5'][0], 'r')
                    c_min = f['0'][0:]
                    print('c_min: ', c_min)
                    f = h5py.File([last_calib + '\\c_max.hdf5'][0], 'r')
                    c_max = f['0'][0:]
                    print('c_max: ', c_max)
                    f = h5py.File([last_calib + '\\c_select.hdf5'][0], 'r')
                    c_select = f['0'][0:]
                    print('previously existing calibration loaded')

        print('Running calibration...')
        exp.run(DataCollection())
    elif args.test:
        N_TRIALS = cp.getint('control', 'n_trials')
        N_CATCH = cp.getint('control', 'n_catch')
        N_REGBLOCKS = cp.getint('control', 'n_regBlocks')
        N_INTBLOCKS = cp.getint('control', 'n_introBlocks')
        TARGETS = [i for i in range(NUM_TARGETS)]
        INTERFACE = cp.get('experiment', 'interface')
        WIN_SIZE_REST = cp.getfloat('control', 'win_size_rest')

        TRIAL_INTERVAL = cp.getfloat('control', 'trial_interval')
        REACH_LENGTH = cp.getfloat('control', 'reach')
        HOLD_LENGTH = cp.getfloat('control', 'hold')
        SCORE_LENGTH = cp.getfloat('control', 'score_present')
        DISPLAY_MONITOR = cp.getint('control', 'display_monitor')

        # download calibration info
        root_subject = os.path.join(os.path.dirname(os.path.realpath(__file__)),'data', exp.subject)
        subfolders = [f.path for f in os.scandir(root_subject) if f.is_dir()]
        calib_ind = np.array([])
        for i in range(len(subfolders)):
            if 'calibration_20' in subfolders[i]:
                calib_ind = np.append(calib_ind, i)
        last_calib = subfolders[int(calib_ind[-1:])]

        f = h5py.File([last_calib + '\\c_min.hdf5'][0], 'r')
        c_min = f['0'][0:]
        print('c_min: ', c_min)
        f = h5py.File([last_calib + '\\c_max.hdf5'][0], 'r')
        c_max = f['0'][0:]
        print('c_max: ', c_max)
        f = h5py.File([last_calib + '\\c_select.hdf5'][0], 'r')
        c_select = f['0'][0:]
        print('c_select: ',c_select)

        # update targets based on number of n_trials
        if N_TRIALS%len(TARGETS) != 0:
            raise ValueError('Please make sure number of trials is a multiple of number of targets.')
        TARGETS = TARGETS*int(N_TRIALS/len(TARGETS))

        # determine control channels
        CONTROL_CHANNELS = np.array([])
        for i in range(channels_task):
            CONTROL_CHANNELS = np.append(CONTROL_CHANNELS, np.where(c_select == i)[0][0])
        CONTROL_CHANNELS = CONTROL_CHANNELS.astype(int)
        control_channels_overwrite = cp.getint('control', 'control_channels_overwrite')
        if control_channels_overwrite:
            CONTROL_CHANNELS_NEW = np.array([])
            new_channel_list = list(map(int, (cp.get('control', 'control_channels').split(','))))

            print('CHANNELS: ', CHANNELS)
            print('new_channel_list ', new_channel_list)

            for i in range(len(new_channel_list)):
                print(CHANNELS.index(new_channel_list[i]))
                CONTROL_CHANNELS_NEW = np.append(CONTROL_CHANNELS_NEW, CHANNELS.index(new_channel_list[i]))
                CONTROL_CHANNELS_NEW = CONTROL_CHANNELS_NEW.astype(int)
            if len(CONTROL_CHANNELS_NEW) != channels_task:
                raise ValueError('Trying to overwrite the wrong amount of control channels.')
            elif np.any([i > n_channels-1 for i in CONTROL_CHANNELS_NEW]):
                raise ValueError('The value for one of the control channels is higher than the amount of channels in the experiment.')
            elif np.any([[c_min[i] == 0 for i in CONTROL_CHANNELS_NEW], [c_max[i] == 1 for i in CONTROL_CHANNELS_NEW]]):
                raise ValueError('One of the control channels is not calibrated.')
            else:
                CONTROL_CHANNELS = CONTROL_CHANNELS_NEW

        # exit()

        # set interface variables based on control task
        if INTERFACE == 'V-shape':
            print('Interface: V-shape')
            UI_XY_ORIGIN = 0., -0.9
            UI_XY_SCALE = 1.5
            UI_ROTATION = 45
            UI_THETA_TARGET = 22.5
        elif INTERFACE == 'centre-around':
            print('Interface: centre-around')
            UI_XY_ORIGIN = 0., 0.
            UI_XY_SCALE = 1
            UI_ROTATION = 22.5
            UI_THETA_TARGET = 45
        else:
            raise ValueError('Unknown interface. Please choose either V-shape or centre-around.')

        exp.run(RealTimeControl())

