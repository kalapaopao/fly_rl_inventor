"""Desktop editor for the existing unified initialization configuration."""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / 'sim', _REPO_ROOT / 'rl', _REPO_ROOT / 'ui', _REPO_ROOT / 'scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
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
 position='起飞位置区域（以敌方基地为圆心）',enabled='启用位置随机化',inner_radius_m='最近发射距离 m（离基地）',outer_radius_m='最远发射距离 m（离基地）',reference_radius_m='标称发射距离 m（实场24.443）',
 sector_center_deg='发射区方位角 °（左上角-15.85）',sector_angle_deg='发射区左右宽度 °（泛化角）',show_region='按H键显示发射区与赛场框',height='发射滑轨参考高度',min_m='最低高度 m',max_m='最高高度 m',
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
 vision_stress_dr='真机1/3视觉压力随机化（GRU训练）',normal_ratio='正常视觉局占比',heavy_drop_ratio='高随机丢帧局占比',mid_third_cutoff_ratio='中段1/3后末段盲飞占比',late_open_ratio='晚开眼末段1/3视觉占比',heavy_drop_prob_range='高随机丢帧概率范围',mid_cutoff_t_air_s_range='末段断灯盲飞开始时刻范围 s',late_open_t_air_s_range='晚开眼首次见灯时刻范围 s',
 distance_matched='距离自适应初速',ref_radius_m='标定基准半径 m',ref_speed_m_s='标定基准初速 m/s',slope_m_s_per_m='初速距离斜率 (m/s)/m',scatter_m_s='初速随机散布 ±m/s',
 servo_link='舵机与串口链路参数',angle_limit_deg='舵角限幅 °',servo_rate_deg_s='舵机转速 °/s',servo_lag_ms='舵机一阶滞后 ms',link_delay_ms='串口延迟 ms',link_jitter_ms='串口抖动 ms',corrupt_probability='误码丢包率',watchdog_ms='失联看门狗 ms',imu_delay_ms='IMU上行延迟 ms',
 launch_rail='0.5m 发射滑轨机构',invert_ship_180='飞船倒挂180°发射',rail_length_m='滑轨长度 m',slider_mass_kg='滑块质量 kg',rail_friction_mu='滑轨摩擦系数',hook_pos_body_m='挂钩机体系坐标 m',hook_tip_off_gain='离轨抬头扰动增益',
 base_slider='基地顶部滑块（随机固定靶）',randomize_on_reset='启用横梁随机固定位置（每次重置随机）',limit_m='横梁单侧最大行程 m（规则±0.28）',
 landing_zone='🎯 目标落点D形散布区（最高优先级）',radius_m='落点散布区半径 R (m)',front_flat_ratio='正面平切比例（默认2/3=1.0m）',auto_link_launch_params='改半径时自动联动朝向与初速散布')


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
        root.option_add('*Font',self.ui_font)
        style=ttk.Style(root);style.configure('.',font=self.ui_font)
        style.configure('Treeview',rowheight=26,font=self.ui_font,background='#ffffff',fieldbackground='#ffffff')
        style.configure('Treeview.Heading',font=(family,10,'bold'))
        self.root=root;self.config=settings();self.paths={}
        root.title('RM2027 仿真场景与参数管理面板');root.geometry('1180x780')
        bar=ttk.Frame(root);bar.pack(fill='x',padx=10,pady=8)
        ttk.Button(bar,text='✓ 校验并刷新',command=self.preview).pack(side='left')
        ttk.Button(bar,text='💾 保存配置(自动备份)',command=self.save).pack(side='left',padx=6)
        ttk.Button(bar,text='↻ 重新读取',command=self.reload).pack(side='left',padx=(0,14))
        ttk.Label(bar,text='RM2027 一键目标预设：').pack(side='left')
        ttk.Button(bar,text='🎯 敌方基地 (24.44m)',command=lambda:self.apply_target_preset('base')).pack(side='left',padx=4)
        ttk.Button(bar,text='🎯 前哨站 (15.20m)',command=lambda:self.apply_target_preset('outpost')).pack(side='left',padx=4)
        # Top-priority Landing Zone Radius R quick control
        lz_bar=ttk.Frame(root);lz_bar.pack(fill='x',padx=10,pady=(0,4))
        lz_cfg=self.config.setdefault('landing_zone',{'radius_m':1.5,'front_flat_ratio':0.6667,'auto_link_launch_params':True})
        self.var_lz_r=tk.StringVar(value=str(lz_cfg.get('radius_m',1.5)))
        ttk.Label(lz_bar,text='🎯 落点散布区半径 R (m) [最高优先级]:',font=(family,10,'bold'),foreground='#0d47a1').pack(side='left')
        ent_r=ttk.Entry(lz_bar,textvariable=self.var_lz_r,width=7);ent_r.pack(side='left',padx=6)
        ent_r.bind('<Return>',lambda _e:self.apply_landing_radius())
        ttk.Button(lz_bar,text='应用半径并联动朝向/初速',command=self.apply_landing_radius).pack(side='left',padx=4)
        ttk.Label(lz_bar,text='（改 R 后自动等比例缩放双建筑 D 形区，并同步调整 Yaw/Pitch/初速散布；其余高级参数已折叠防误改）',foreground='#445566').pack(side='left',padx=6)
        pane=ttk.Panedwindow(root,orient='horizontal');pane.pack(fill='both',expand=True,padx=10,pady=8)
        left=ttk.Frame(pane);right=ttk.Frame(pane);pane.add(left,weight=1);pane.add(right,weight=1)
        self.tree=ttk.Treeview(left,columns=('value',));self.tree.heading('#0',text='参数名称',anchor='w');self.tree.heading('value',text='当前值 / 范围',anchor='w')
        self.tree.column('#0',width=275,minwidth=200,stretch=False);self.tree.column('value',width=210,minwidth=140,stretch=True)
        self.tree.tag_configure('section',background='#e6eef8',foreground='#123456',font=(family,10,'bold'))
        self.tree.tag_configure('even',background='#ffffff')
        self.tree.tag_configure('odd',background='#f3f6fa')
        scroll=ttk.Scrollbar(left,command=self.tree.yview);self.tree.configure(yscrollcommand=scroll.set)
        scroll.pack(side='right',fill='y');self.tree.pack(fill='both',expand=True);self.tree.bind('<Double-1>',self.edit)
        self.canvas=tk.Canvas(right,bg='#22262c',height=440);self.canvas.pack(fill='both',expand=True)
        self.description=tk.StringVar();ttk.Label(right,textvariable=self.description,wraplength=460,justify='left').pack(fill='x',pady=10)
        self.fill();root.after(150,self.preview)

    def apply_landing_radius(self):
        try:
            R=float(self.var_lz_r.get())
            if not (0.2<=R<=4.0):raise ValueError('落点区半径 R 须在 0.2 ~ 4.0 m 之间')
        except Exception as e:
            messagebox.showerror('输入无效',str(e));return
        lz=self.config.setdefault('landing_zone',{'radius_m':1.5,'front_flat_ratio':0.6667,'auto_link_launch_params':True})
        lz['radius_m']=round(R,3)
        if lz.get('auto_link_launch_params',True):
            ratio=R/1.5
            self.config['attitude']['yaw']['half_range_deg']=round(max(0.3,min(5.0,2.0*ratio)),2)
            self.config['attitude']['pitch']['half_range_deg']=round(max(0.3,min(4.0,1.5*ratio)),2)
            ls=self.config['launch_speed']
            sc=round(max(0.05,min(0.6,0.22*ratio)),3)
            ls['scatter_m_s']=sc
            v_ref=float(ls.get('ref_speed_m_s',ls.get('value_m_s',18.8)))
            half_span=max(0.5,round(2.8*sc,2))
            ls['range_m_s']=[round(v_ref-half_span,2),round(v_ref+half_span,2)]
        self.fill();self.preview()

    def apply_target_preset(self,mode):
        ls=self.config['launch_speed']
        sc=float(ls.get('scatter_m_s',0.22))
        half_span=max(0.5,round(2.8*sc,2))
        if mode=='outpost':
            ls['ref_speed_m_s']=14.35;ls['value_m_s']=14.35;ls['range_m_s']=[round(14.35-half_span,2),round(14.35+half_span,2)]
        else:
            ls['ref_speed_m_s']=18.8;ls['value_m_s']=18.8;ls['range_m_s']=[round(18.8-half_span,2),round(18.8+half_span,2)]
        self.fill();self.preview()

    def fill(self):
        self.tree.delete(*self.tree.get_children());self.paths={}
        row_idx=[0]
        def walk(value,parent='',path=()):
            for k,v in value.items():
                if k=='guide':continue
                is_sec=isinstance(v,dict)
                tag='section' if (is_sec and len(path)==0) else ('even' if row_idx[0]%2==0 else 'odd')
                row_idx[0]+=1
                item=self.tree.insert(parent,'end',text=LABELS.get(k,k),values=('' if is_sec else json.dumps(v,ensure_ascii=False),),open=(len(path)<1 and k in ('landing_zone','position')),tags=(tag,))
                if is_sec:walk(v,item,path+(k,))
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
            width=max(c.winfo_width(),420);height=max(c.winfo_height(),360)
            # Map RM2027 28m x 15m field (Y in [-2.075, 25.925], X in [-7.5, 7.5]) onto canvas
            scale=min((width-60)/16.0,(height-70)/29.0);ox=width/2;oy=36
            def w2c(wx,wy):return ox+wx*scale,oy+(25.925-wy)*scale
            # 28m x 15m field rectangle + centerlines
            x0,y0=w2c(-7.5,25.925);x1,y1=w2c(7.5,-2.075)
            c.create_rectangle(x0,y0,x1,y1,outline='#8899aa',width=2)
            c.create_line(*w2c(-7.5,11.925),*w2c(7.5,11.925),fill='#444c56',dash=(4,4))
            c.create_line(*w2c(0.0,25.925),*w2c(0.0,-2.075),fill='#444c56',dash=(4,4))
            # Launch sector polygon around Base(0, 23.514)
            half=math.radians(p['sector_angle_deg']/2);c_ang=math.radians(p.get('sector_center_deg',0.0))
            angles=[c_ang-half+2*half*i/60 for i in range(61)]
            def sec_pt(r,t):return w2c(r*math.sin(t),23.514-r*math.cos(t))
            pts=[sec_pt(p['outer_radius_m'],t) for t in angles]+[sec_pt(p['inner_radius_m'],t) for t in reversed(angles)]
            if p['show_region']:c.create_polygon(*[v for xy in pts for v in xy],fill='#2d5a4c',outline='#38d39f',width=2)
            # Sightlines & markers: Launcher(-6.674,0), Outpost(-3.900,14.949), Base(0,23.514)
            lx,ly=w2c(-6.674,0.0);oxp,oyp=w2c(-3.900,14.949);bx,by=w2c(0.0,23.514)
            # Draw proportional D-shaped landing zones on BOTH Base & Outpost
            lz=self.config.get('landing_zone',{})
            R_lz=float(lz.get('radius_m',1.5));fr_lz=min(0.95,max(0.1,float(lz.get('front_flat_ratio',0.6667))))
            a0=math.acos(fr_lz)
            def draw_2d_dzone(cx_w,cy_w,outline_col):
                ths=[a0+(2*math.pi-2*a0)*i/36 for i in range(37)]
                dpts=[w2c(cx_w+R_lz*math.sin(t),cy_w-R_lz*math.cos(t)) for t in ths]
                c.create_polygon(*[v for xy in dpts for v in xy],fill='',outline=outline_col,width=2)
            draw_2d_dzone(0.0,23.514,'#22ee55')
            draw_2d_dzone(-3.900,14.949,'#ffdd22')
            c.create_line(lx,ly,bx,by,fill='#22ee55',width=2)
            c.create_line(lx,ly,oxp,oyp,fill='#ffdd22',width=2)
            c.create_oval(bx-5,by-5,bx+5,by+5,fill='#22ee55',outline='white');c.create_text(bx+34,by,text='基地',fill='#22ee55',font=self.ui_font)
            c.create_oval(oxp-5,oyp-5,oxp+5,oyp+5,fill='#ffdd22',outline='white');c.create_text(oxp-32,oyp,text='前哨',fill='#ffdd22',font=self.ui_font)
            c.create_oval(lx-5,ly-5,lx+5,ly+5,fill='#ffffff',outline='#000000')
            c.create_text(width/2,height-16,text=f"RM2027 28m×15m | 落点D区 R={R_lz:g}m (前切 {R_lz*fr_lz:.2f}m) | 起飞扇区 {p['sector_angle_deg']:g}°",fill='#d0d8e0',font=self.ui_font)
            pitch=a['pitch'];yaw=a['yaw'];h=p['height']
            self.description.set(f"当前初速：{self.config['launch_speed']['range_m_s'] if self.config['launch_speed']['randomization_enabled'] else self.config['launch_speed']['value_m_s']} m/s | 高度：{h['min_m']:g}~{h['max_m']:g} m\nPitch：{pitch['center_deg']-pitch['half_range_deg']:g}~{pitch['center_deg']+pitch['half_range_deg']:g}° | Yaw：{yaw['center_deg']-yaw['half_range_deg']:g}~{yaw['center_deg']+yaw['half_range_deg']:g}° | 温度：{w['temperature_C']['range']} ℃")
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
