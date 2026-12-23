"""Desktop editor for the existing unified initialization configuration."""
import copy
import datetime
import json
import math
import os
import sys
from pathlib import Path
import tkinter as tk
from tkinter import ttk,messagebox
from simulation_randomization import CONFIG,settings,validate_launch_speed
from warp_link_settings import validate_warp_config
from flight_environment import settings as weather_settings
from rail_pitch import sample_pose
from imu_sensor import load_config
from front_camera import settings as camera_settings


def chinese_fonts():
    """Process-local fontconfig fallback; no package/system font installation."""
    if sys.platform.startswith('linux') and Path('/mnt/c/Windows/Fonts/msyh.ttc').exists():
        from xml.sax.saxutils import escape
        folder=CONFIG.parent/'runs'/'editor_fontconfig';folder.mkdir(parents=True,exist_ok=True)
        cfg=folder/'fonts.conf'
        cfg.write_text('<?xml version="1.0"?><!DOCTYPE fontconfig SYSTEM "fonts.dtd"><fontconfig>'
                       '<include ignore_missing="yes">/etc/fonts/fonts.conf</include>'
                       '<dir>/mnt/c/Windows/Fonts</dir><cachedir>'+escape(str(folder/'cache'))+'</cachedir></fontconfig>',encoding='utf-8')
        os.environ['FONTCONFIG_FILE']=str(cfg)
        import ctypes,ctypes.util
        lib=ctypes.CDLL(ctypes.util.find_library('fontconfig'));lib.FcInitReinitialize()


LABELS=dict(launch_speed='弹射初速度与行程',value_m_s='固定初速度 m/s',range_m_s='随机初速度范围 [下限,上限] m/s',stroke_m='有效加速行程 m (用于反推弹射力)',seed='随机种子',display='显示刷新',state_sync_hz='画面同步频率 Hz',panel_hz='面板刷新频率 Hz',
 position='初始位置',enabled='启用',inner_radius_m='内半径 m',outer_radius_m='外半径 m',reference_radius_m='参考半径 m',
 sector_angle_deg='扇区总角度 °',show_region='显示允许区域（编辑器及3D的H辅助线，非碰撞）',height='发射参考高度',min_m='最低高度 m',max_m='最高高度 m',
 attitude='初始姿态',randomize_on_start='初始化时随机采样',reference='朝向基准',pitch='俯仰 Pitch',yaw='偏航 Yaw',
 center_deg='基准角度 °',half_range_deg='正负偏移上限 °',weather='天气环境',randomization_enabled='随机化开关',
 temperature_C='温度 ℃',relative_humidity_pct='相对湿度 %',pressure_Pa='气压 Pa',value='固定值',range='随机范围 [下限,上限]',
 wind='风环境',mean_speed_m_s='平均风速 m/s',direction_world_deg='世界风向 °',max_total_speed_m_s='总风速上限 m/s',
 gust='平滑风变化',amplitude_world_m_s='XYZ 波动幅度 m/s',frequency_hz_range='频率范围 Hz',provenance='参数来源说明',
 imu_noise='IMU 测量噪声',noise_enabled='启用噪声',noise_bandwidth_hz='噪声带宽 Hz',
 accel_noise_density_ug_sqrt_hz='加速度噪声密度 μg/√Hz',gyro_noise_density_mdps_sqrt_hz='陀螺仪噪声密度 mdps/√Hz',
 accel_bias_m_s2='加速度固定偏置 m/s²',gyro_bias_rad_s='角速度固定偏置 rad/s',quantize_16bit='模拟16位量化',
 camera_randomization='相机随机选项',capture_fps='标称帧率 FPS',fps_range='随机帧率范围',interval_jitter_fraction='帧间隔抖动比例',
 drop_probability='丢帧/丢包概率',noise_std_rgb='像素噪声标准差',schema_version='配置版本',
 body_dynamics='本体质量/质心/惯量随机化',mass_scale='总质量倍率',com_offset_x_m='质心X偏移 m',com_offset_y_m='质心Y偏移 m',com_offset_z_m='质心Z偏移 m',inertia_scale='转动惯量倍率',
 aero_uncertainty='气动系数与四尾板零位随机化',cl_alpha_scale='升力斜率倍率',drag_scale='阻力系数倍率',stall_angle_offset_deg='失速角偏移 °',cp_offset_chord='压心偏移 (弦长比)',fin_trim_half_range_deg='四尾板独立零位半幅 °',fixed_wing_twist_half_range_deg='四固定X翼微扭转半幅 °',
 launch_tip_off='弹射离架初始角速度冲击',initial_roll_deg='初始装填滚转角 °',pitch_rate_deg_s='俯仰初角速度 °/s',yaw_rate_deg_s='偏航初角速度 °/s',roll_rate_deg_s='滚转初角速度 °/s',
 gust_pulse='短时阵风脉冲',peak_speed_m_s='阵风峰值风速 m/s',start_s_range='阵风开始时间范围 s',duration_s_range='阵风持续时长范围 s',
 perception_and_contact='视觉退化与停机板摩擦随机化',camera_pitch_offset_deg='相机安装俯仰微偏 °',camera_yaw_offset_deg='相机安装偏航微偏 °',vision_pixel_jitter_px='检测像素抖动 px',vision_dropout_prob='视觉随机漏检率',landing_plate_friction='停机板摩擦系数',
 vision_stress_dr='真机1/3视觉压力随机化（GRU训练）',normal_ratio='正常视觉局占比',heavy_drop_ratio='高随机丢帧局占比',mid_third_cutoff_ratio='中段1/3后末段盲飞占比',late_open_ratio='晚开眼末段1/3视觉占比',heavy_drop_prob_range='高随机丢帧概率范围',mid_cutoff_t_air_s_range='末段断灯盲飞开始时刻范围 s',late_open_t_air_s_range='晚开眼首次见灯时刻范围 s')


def validate(c):
    settings(config=c)
    validate_warp_config(c)
    validate_launch_speed(c['launch_speed'])
    p=c['position'];h=p['height']
    if not 0<=p['inner_radius_m']<p['outer_radius_m']:raise ValueError('内半径必须小于外半径')
    if not p['inner_radius_m']<=p['reference_radius_m']<=p['outer_radius_m']:raise ValueError('参考半径须在区域内')
    if not 0<p['sector_angle_deg']<=360:raise ValueError('扇区角须在0~360度')
    if not 0<h['min_m']<=h['max_m']:raise ValueError('高度须满足0<下限<=上限')
    sample_pose(c['attitude'],42);weather_settings(config=c['weather'])
    load_config(noise_overrides=c['imu_noise']);camera_settings(sensor_overrides=c['camera_randomization'])
    d=c['display']
    if not 1<=d['panel_hz']<=d['state_sync_hz']<=240:raise ValueError('显示频率范围无效')
    json.dumps(c,allow_nan=False)


class Editor:
    def __init__(self,root):
        import tkinter.font as tkfont
        families=tkfont.families(root)
        family=next((f for f in ('Microsoft YaHei','Noto Sans CJK SC','WenQuanYi Micro Hei') if f in families),'sans-serif')
        self.ui_font=(family,10)
        for name in ('TkDefaultFont','TkTextFont','TkMenuFont','TkHeadingFont','TkCaptionFont'):
            tkfont.nametofont(name).configure(family=family,size=10)
        root.option_add('*Font',self.ui_font);ttk.Style(root).configure('.',font=self.ui_font)
        self.root=root;self.config=settings();self.paths={}
        root.title('Warp 环境参数管理（初始化 / 天气 / DR与传感器）');root.geometry('1150x760')
        bar=ttk.Frame(root);bar.pack(fill='x',padx=10,pady=8)
        ttk.Button(bar,text='校验并刷新预览',command=self.preview).pack(side='left')
        ttk.Button(bar,text='保存到统一配置（自动备份）',command=self.save).pack(side='left',padx=8)
        ttk.Button(bar,text='重新读取文件',command=self.reload).pack(side='left')
        ttk.Label(root,text='三个参数组：初始化、天气、DR/传感器；双击按JSON编辑。保存后重启Warp预览/训练生效；通讯面板仅热改预览。').pack(anchor='w',padx=10)
        pane=ttk.Panedwindow(root,orient='horizontal');pane.pack(fill='both',expand=True,padx=10,pady=8)
        left=ttk.Frame(pane);right=ttk.Frame(pane);pane.add(left,weight=3);pane.add(right,weight=2)
        self.tree=ttk.Treeview(left,columns=('value',));self.tree.heading('#0',text='参数路径 / 选项');self.tree.heading('value',text='当前定值 / 范围')
        self.tree.column('#0',width=270);self.tree.column('value',width=210)
        scroll=ttk.Scrollbar(left,command=self.tree.yview);self.tree.configure(yscrollcommand=scroll.set)
        scroll.pack(side='right',fill='y');self.tree.pack(fill='both',expand=True);self.tree.bind('<Double-1>',self.edit)
        self.canvas=tk.Canvas(right,bg='#f2f4f6',height=420);self.canvas.pack(fill='both',expand=True)
        self.description=tk.StringVar();ttk.Label(right,textvariable=self.description,wraplength=410,justify='left').pack(fill='x',pady=10)
        self.fill();root.after(150,self.preview)

    def fill(self):
        self.tree.delete(*self.tree.get_children());self.paths={}
        def walk(value,parent='',path=()):
            for k,v in value.items():
                if k=='guide':continue
                item=self.tree.insert(parent,'end',text=LABELS.get(k,k),values=('' if isinstance(v,dict) else json.dumps(v,ensure_ascii=False),),open=len(path)<1)
                if isinstance(v,dict):walk(v,item,path+(k,))
                else:self.paths[item]=path+(k,)
        walk(self.config)

    def edit(self,event):
        item=self.tree.identify_row(event.y)
        if item not in self.paths:return
        path=self.paths[item];node=self.config
        for k in path[:-1]:node=node[k]
        win=tk.Toplevel(self.root);win.title('.'.join(path));win.geometry('600x150')
        entry=ttk.Entry(win);entry.pack(fill='x',padx=15,pady=15);entry.insert(0,json.dumps(node[path[-1]],ensure_ascii=False));entry.focus_set()
        def apply():
            try:
                value=json.loads(entry.get());old=node[path[-1]]
                if type(old) is bool and type(value) is not bool:raise ValueError('开关应填写true或false')
                if isinstance(old,(int,float)) and (type(value) not in (int,float) or not math.isfinite(value)):raise ValueError('需要有限数字')
                node[path[-1]]=value;self.fill();win.destroy();self.preview()
            except Exception as e:messagebox.showerror('输入无效',str(e),parent=win)
        ttk.Button(win,text='应用到草稿',command=apply).pack();entry.bind('<Return>',lambda e:apply())

    def preview(self):
        try:
            validate(self.config);p=self.config['position'];a=self.config['attitude'];w=self.config['weather'];c=self.canvas;c.delete('all')
            width=max(c.winfo_width(),350);height=max(c.winfo_height(),350);scale=min(width*.43,height*.65)/p['outer_radius_m'];cx=width/2;cy=60
            def point(r,angle):return cx+r*scale*math.sin(angle),cy+r*scale*math.cos(angle)
            half=math.radians(p['sector_angle_deg']/2);angles=[-half+2*half*i/100 for i in range(101)]
            points=[point(p['outer_radius_m'],t) for t in angles]+[point(p['inner_radius_m'],t) for t in reversed(angles)]
            if p['show_region']:c.create_polygon(*[v for xy in points for v in xy],fill='#c7ded6',outline='#16765e',width=2)
            c.create_oval(cx-7,cy-7,cx+7,cy+7,fill='#189a39');c.create_text(cx,cy-24,text='固定基地中心；下方为基地正面',font=self.ui_font)
            c.create_text(cx,cy+p['outer_radius_m']*scale+25,text=f"{p['inner_radius_m']:g}~{p['outer_radius_m']:g} m / 总扇区 {p['sector_angle_deg']:g}°",font=self.ui_font)
            pitch=a['pitch'];yaw=a['yaw'];h=p['height']
            self.description.set(f"区域示意（连续二维范围）\n初速度：{self.config['launch_speed']['range_m_s'] if self.config['launch_speed']['randomization_enabled'] else self.config['launch_speed']['value_m_s']} m/s\n高度参考点：{h['min_m']:g}~{h['max_m']:g} m\nPitch：{pitch['center_deg']-pitch['half_range_deg']:g}~{pitch['center_deg']+pitch['half_range_deg']:g}°\nYaw相对绿灯水平基准：{yaw['center_deg']-yaw['half_range_deg']:g}~{yaw['center_deg']+yaw['half_range_deg']:g}°\n温度：{w['temperature_C']['range']} ℃\n湿度：{w['relative_humidity_pct']['range']} %\n绿色区域为配置边界，不代表采样点或预测落点。关闭随机开关后使用现有程序固定值规则。")
        except Exception as e:self.description.set('草稿尚未通过校验：'+str(e))

    def save(self):
        try:
            validate(self.config)
            folder=CONFIG.parent/'runs'/'initialization_editor_backups';folder.mkdir(parents=True,exist_ok=True)
            backup=folder/(datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.json');backup.write_bytes(CONFIG.read_bytes())
            temp=CONFIG.with_suffix('.tmp.json');temp.write_text(json.dumps(self.config,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
            settings(temp);temp.replace(CONFIG)
            messagebox.showinfo('保存成功',f'配置已保存。重启Warp预览和训练程序生效；正在运行的训练不热改。\n备份：{backup}')
        except Exception as e:messagebox.showerror('未保存',str(e))

    def reload(self):
        if messagebox.askyesno('重新读取','放弃窗口中尚未保存的草稿，重新读取配置？'):
            self.config=settings();self.fill();self.preview()


if __name__=='__main__':
    chinese_fonts()
    root=tk.Tk();Editor(root);root.mainloop()
